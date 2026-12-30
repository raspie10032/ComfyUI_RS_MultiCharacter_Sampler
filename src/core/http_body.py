# SPDX-License-Identifier: GPL-3.0-only
"""Bound preview and workspace request bodies before parsing them."""


async def read_text(request, limit, message):
    server_limit = getattr(request, 'client_max_size', 0)
    if server_limit:
        limit = min(limit, server_limit)
    if request.content_length is not None and request.content_length > limit:
        raise ValueError(message)
    # A short read is not EOF. Count bytes delivered by aiohttp, including
    # chunked and transparently decompressed bodies, before UTF-8 decoding.
    data = bytearray()
    while chunk := await request.content.read(min(65536, limit + 1 - len(data))):
        if len(data) + len(chunk) > limit:
            raise ValueError(message)
        data.extend(chunk)
    return data.decode('utf-8')
