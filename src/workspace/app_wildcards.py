# SPDX-License-Identifier: GPL-3.0-only
"""Local text wildcards for the workspace. No generation or model dependencies."""
from fnmatch import fnmatchcase
from pathlib import Path
import random
import re

TOKEN = re.compile(r'__([^\n]+?)__')
CHOICE = re.compile(r'(?<!\\)\{([^{}]*\|[^{}]*)\}')
MAX_PROMPTS = 12
MAX_DEPTH = 32
MAX_TEXT = 256_000
MAX_FILE_BYTES = 8 * 1024 * 1024

# Keep readable legacy errors for older workspace clients. New clients render
# the code in their current locale and interpolate only the original filename.
_ERRORS = {
    'wildcardInvalidPrompts': '프롬프트는 {limit}개 이하의 텍스트로 전달해 주세요.',
    'wildcardInvalidSeed': '와일드카드 시드는 0 이상 정수로 지정해 주세요.',
    'wildcardTooLarge': '와일드카드 파일이 너무 큽니다: {name} (최대 {limit} MiB)',
    'wildcardEmpty': '와일드카드 파일이 비어 있습니다: {name}',
    'wildcardDepth': '와일드카드 중첩은 {limit}단계까지 지원합니다.',
    'wildcardBudget': '와일드카드 확장이 너무 많습니다. 중첩을 줄여 주세요.',
    'wildcardAmbiguous': '와일드카드 이름이 겹칩니다: {name}. 목록에서 전체 이름을 선택해 주세요.',
    'wildcardNotFound': '와일드카드를 찾을 수 없습니다: {name}. 목록을 새로고침해 주세요.',
    'wildcardCycle': '와일드카드가 순환 참조합니다: {name}',
    'wildcardPromptTooLong': '확장된 프롬프트가 너무 깁니다. 중첩을 줄여 주세요.',
    'wildcardChoiceDepth': '선택지 중첩이 너무 깊습니다. 중첩을 줄여 주세요.',
    'wildcardInvalidRequest': '와일드카드 요청 형식을 확인해 주세요.',
    'wildcardListFailed': '와일드카드 파일 목록을 읽을 수 없습니다.',
    'wildcardReadFailed': '와일드카드 파일을 읽을 수 없습니다. 파일 및 인코딩을 확인해 주세요.',
}


class WildcardError(ValueError):
    def __init__(self, code, **params):
        super().__init__(_ERRORS[code].format(**params))
        self.code = code
        self.params = params

    def payload(self):
        return {'error': str(self), 'error_code': self.code, 'error_params': self.params}


def roots():
    import folder_paths
    found = []

    def add(source, root, relative):
        root = Path(root).resolve()
        try:
            directory = (root / relative).resolve()
        except (OSError, RuntimeError):
            return
        if directory.is_relative_to(root):
            found.append((source, directory))

    add('user', folder_paths.get_user_directory(), 'wildcards')
    add('comfy', folder_paths.base_path, 'wildcards')
    for custom in folder_paths.get_folder_paths('custom_nodes'):
        directory = Path(custom).resolve()
        if directory.is_dir():
            for package in sorted(directory.iterdir()):
                if package.is_dir():
                    for name in ('wildcards', 'custom_wildcards'):
                        add(f'{package.name}:{name}', directory, Path(package.name) / name)
    return found


def inventory(directories=None):
    files = {}
    for source, directory in roots() if directories is None else directories:
        directory = directory.resolve()
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob('*.txt')):
            try:
                resolved = path.resolve()
            except (OSError, RuntimeError):
                continue
            if not resolved.is_relative_to(directory) or not resolved.is_file():
                continue
            name = path.relative_to(directory).with_suffix('').as_posix()
            files[f'{source}/{name}'] = resolved
    return files


def expand(texts, seed, files):
    if not isinstance(texts, dict) or len(texts) > MAX_PROMPTS or any(
            not isinstance(k, str) or not isinstance(v, str) or len(v) > MAX_TEXT
            for k, v in texts.items()):
        raise WildcardError('wildcardInvalidPrompts', limit=MAX_PROMPTS)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**64 - 1:
        raise WildcardError('wildcardInvalidSeed')
    entries = {}
    budget = 4096

    def read(key):
        if key not in entries:
            path = files[key]
            with path.open('rb') as source:
                raw = source.read(MAX_FILE_BYTES + 1)
            if len(raw) > MAX_FILE_BYTES:
                raise WildcardError('wildcardTooLarge', name=key, limit=MAX_FILE_BYTES // (1024 * 1024))
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = raw.decode('cp1252')
            entries[key] = [line.strip() for line in text.splitlines()
                            if line.strip() and not line.lstrip().startswith('#')]
        if not entries[key]:
            raise WildcardError('wildcardEmpty', name=key)
        return entries[key]

    def resolve(text, rng, stack=()):
        nonlocal budget
        if len(stack) > MAX_DEPTH:
            raise WildcardError('wildcardDepth', limit=MAX_DEPTH)

        def token(match):
            nonlocal budget
            budget -= 1
            if budget < 0:
                raise WildcardError('wildcardBudget')
            name = match[1].strip().replace('\\', '/')
            if name in files:
                keys = [name]
            else:
                keys = [key for key in files if key.split('/', 1)[1] == name]
                if not keys and '*' in name:
                    keys = [key for key in files if fnmatchcase(key, name) or fnmatchcase(key.split('/', 1)[1], name)]
                elif len(keys) > 1:
                    raise WildcardError('wildcardAmbiguous', name=name)
            if not keys:
                raise WildcardError('wildcardNotFound', name=name)
            key = rng.choice(sorted(keys))
            if key in stack:
                raise WildcardError('wildcardCycle', name=key)
            return resolve(rng.choice(read(key)), rng, (*stack, key))

        for _ in range(33):
            previous = text
            text = CHOICE.sub(lambda m: rng.choice(m[1].split('|')).strip(), text)
            text = TOKEN.sub(token, text)
            if len(text) > MAX_TEXT:
                raise WildcardError('wildcardPromptTooLong')
            if text == previous:
                return text
        raise WildcardError('wildcardChoiceDepth')

    # Each field has its own stream. Editing a background or hiding a slot must
    # not change the character selected for another field at the same seed.
    return {key: resolve(value, random.Random(f'{seed}:{key}')) for key, value in texts.items()}


def register_routes():
    try:
        from server import PromptServer
        from aiohttp import web
    except ImportError:
        return
    server = getattr(PromptServer, 'instance', None)
    if server is None:
        return

    @server.routes.get('/rs_mc/app/wildcards')
    async def listing(request):
        import asyncio
        try:
            files = await asyncio.to_thread(inventory)
        except (OSError, RuntimeError, ValueError):
            return web.json_response(WildcardError('wildcardListFailed').payload(), status=400)
        return web.json_response({'files': sorted(files), 'syntax': '__name__ / {a|b}'})

    @server.routes.post('/rs_mc/app/wildcards/resolve')
    async def resolving(request):
        import asyncio
        try:
            import json
            from .http_body import read_text
            # Allow JSON escapes for every prompt plus keys and seed.
            limit = MAX_PROMPTS * MAX_TEXT * 12 + 65536
            data = json.loads(await read_text(request, limit, 'Wildcard request is too large.'))
            if not isinstance(data, dict):
                raise WildcardError('wildcardInvalidRequest')
            def run():
                return expand(data.get('texts'), data.get('seed'), inventory())
            return web.json_response({'texts': await asyncio.to_thread(run)})
        except WildcardError as error:
            return web.json_response(error.payload(), status=400)
        except (OSError, RuntimeError, UnicodeError):
            return web.json_response(WildcardError('wildcardReadFailed').payload(), status=400)
        except ValueError:
            return web.json_response(WildcardError('wildcardInvalidRequest').payload(), status=400)


register_routes()
