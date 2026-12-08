// SPDX-License-Identifier: GPL-3.0-only
const bodyLabels = {
    en: ['Person {n} body type', 'Preset', 'Adult', 'Teen', 'Child'],
    ko: ['{n}번 체형', '프리셋 그대로', '성인', '청소년', '어린이'],
    ja: ['人物{n}の体型', 'プリセット', '成人', '十代', '子ども'],
    zh: ['人物 {n} 体型', '沿用预设', '成人', '青少年', '儿童'],
    'zh-TW': ['人物 {n} 體型', '沿用預設', '成人', '青少年', '兒童'],
};
const bodyTypes = ['preset', 'adult', 'teen', 'child'];

export function parseSceneWildcard(value) {
    if (typeof value !== 'string') return null;
    const match = /^__pose\/([1-3])\/(G|S|Q|E|all)(?:\/([a-z]+(?:,[a-z]+){0,2}))?__$/i.exec(value.trim());
    if (!match) return null;
    const [, count, rating, bodyText] = match;
    const bodies = bodyText?.toLowerCase().split(',') ?? [];
    if (bodies.length && (bodies.length !== Number(count) || bodies.some(body => !bodyTypes.includes(body)))) return null;
    return {count, rating: rating.length === 1 ? rating.toUpperCase() : 'all', bodies};
}

export function formatSceneWildcard(count, rating, bodies) {
    const suffix = bodies.some(body => body !== 'preset') ? `/${bodies.join(',')}` : '';
    return `__pose/${count}/${rating}${suffix}__`;
}

export function addSceneBodyPicker(container, locale) {
    const [caption, ...choices] = bodyLabels[locale] ?? bodyLabels.en;
    const rows = Array.from({length: 3}, (_, i) => {
        const row = document.createElement('label');
        const title = document.createElement('span');
        title.textContent = caption.replace('{n}', i + 1);
        const select = document.createElement('select');
        for (const [j, value] of bodyTypes.entries()) {
            const option = document.createElement('option');
            option.value = value;
            option.textContent = choices[j];
            select.append(option);
        }
        select.value = 'preset';
        row.append(title, select);
        container.append(row);
        return {row, select};
    });
    return {
        show(count) {
            rows.forEach(({row}, i) => { row.hidden = i >= Number(count); });
        },
        read(count) {
            return rows.slice(0, Number(count)).map(({select}) => select.value);
        },
        write(bodies) {
            rows.forEach(({select}, i) => { select.value = bodies[i] ?? 'preset'; });
        },
    };
}
