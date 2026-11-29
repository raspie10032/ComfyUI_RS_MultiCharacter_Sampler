// SPDX-License-Identifier: GPL-3.0-only
// Keys shared with the Python API. Column order matches the workspace dictionary.
export const diagnosticMessages = {
    wildcardInvalidPrompts: [
        "Send up to {limit} text prompts.", "프롬프트는 텍스트로 최대 {limit}개까지 입력해 주세요.",
        "プロンプトはテキストで{limit}件まで指定できます。", "最多可提交 {limit} 条文本提示词。", "最多可提交 {limit} 則文字提示詞。",
    ],
    wildcardInvalidSeed: [
        "Use a nonnegative integer for the wildcard seed.", "와일드카드 시드는 0 이상의 정수로 지정해 주세요.",
        "ワイルドカードのシードには0以上の整数を指定してください。", "通配符种子必须是非负整数。", "萬用字元種子必須是非負整數。",
    ],
    wildcardTooLarge: [
        "Wildcard file {name} exceeds the {limit} MiB limit.", "와일드카드 파일 {name}이 {limit} MiB를 초과합니다.",
        "ワイルドカードファイル「{name}」は上限の{limit} MiBを超えています。", "通配符文件「{name}」超过 {limit} MiB 的上限。", "萬用字元檔案「{name}」超過 {limit} MiB 上限。",
    ],
    wildcardEmpty: [
        "Wildcard file {name} has no entries.", "와일드카드 파일 {name}에 항목이 없습니다.",
        "ワイルドカードファイル「{name}」に候補がありません。", "通配符文件「{name}」中没有可用条目。", "萬用字元檔案「{name}」中沒有可用項目。",
    ],
    wildcardDepth: [
        "Wildcards can be nested up to {limit} levels deep.", "와일드카드는 최대 {limit}단계까지 중첩할 수 있습니다.",
        "ワイルドカードの入れ子は{limit}階層までです。", "通配符最多可嵌套 {limit} 层。", "萬用字元最多可巢狀展開 {limit} 層。",
    ],
    wildcardBudget: [
        "Too many wildcard expansions. Reduce nesting.", "와일드카드 확장이 너무 많습니다. 중첩을 줄여 주세요.",
        "ワイルドカードの展開回数が上限を超えました。入れ子を減らしてください。", "通配符展开次数过多。请减少嵌套。", "萬用字元展開次數過多。請減少巢狀層數。",
    ],
    wildcardAmbiguous: [
        "Several wildcards match {name}. Select the full name from the list.", "이름이 {name}인 와일드카드가 여러 개입니다. 목록에서 전체 이름을 선택해 주세요.",
        "「{name}」に一致するワイルドカードが複数あります。一覧から完全な名前を選んでください。", "多个通配符与「{name}」匹配。请从列表中选择完整名称。", "有多個萬用字元符合「{name}」。請在清單中選取完整名稱。",
    ],
    wildcardNotFound: [
        "Could not find wildcard {name}. Refresh the file list.", "와일드카드 {name}을 찾을 수 없습니다. 파일 목록을 새로고침해 주세요.",
        "ワイルドカード「{name}」が見つかりません。ファイル一覧を更新してください。", "找不到通配符「{name}」。请刷新文件列表。", "找不到萬用字元「{name}」。請重新整理檔案清單。",
    ],
    wildcardCycle: [
        "Wildcard {name} contains a circular reference.", "와일드카드 {name}에 순환 참조가 있습니다.",
        "ワイルドカード「{name}」に循環参照があります。", "通配符「{name}」存在循环引用。", "萬用字元「{name}」含有循環參照。",
    ],
    wildcardPromptTooLong: [
        "The expanded prompt is too long. Reduce nesting.", "확장된 프롬프트가 너무 깁니다. 중첩을 줄여 주세요.",
        "展開後のプロンプトが長すぎます。入れ子を減らしてください。", "展开后的提示词过长。请减少嵌套。", "展開後的提示詞過長。請減少巢狀層數。",
    ],
    wildcardChoiceDepth: [
        "Choices are nested too deeply. Reduce nesting.", "선택지가 너무 깊게 중첩되어 있습니다. 중첩을 줄여 주세요.",
        "選択肢の入れ子が深すぎます。階層を減らしてください。", "选项嵌套过深。请减少嵌套层数。", "選項的巢狀層數過多。請減少層數。",
    ],
    wildcardInvalidRequest: [
        "Check the format of the wildcard request.", "와일드카드 요청 형식을 확인해 주세요.",
        "ワイルドカードのリクエスト形式を確認してください。", "请检查通配符请求的格式。", "請檢查萬用字元請求的格式。",
    ],
    wildcardListFailed: [
        "Could not read the wildcard file list.", "와일드카드 파일 목록을 읽을 수 없습니다.",
        "ワイルドカードのファイル一覧を読み込めません。", "无法读取通配符文件列表。", "無法讀取萬用字元檔案清單。",
    ],
    wildcardReadFailed: [
        "Could not read a wildcard file. Check the file and its encoding.", "와일드카드 파일을 읽을 수 없습니다. 파일과 인코딩을 확인해 주세요.",
        "ワイルドカードファイルを読み込めません。ファイルと文字コードを確認してください。", "无法读取通配符文件。请检查文件及其编码。", "無法讀取萬用字元檔案。請檢查檔案及其編碼。",
    ],
    wildcardHttpError: [
        "Wildcard request failed (HTTP {status}).", "와일드카드 요청에 실패했습니다 (HTTP {status}).",
        "ワイルドカードのリクエストに失敗しました（HTTP {status}）。", "通配符请求失败（HTTP {status}）。", "萬用字元請求失敗（HTTP {status}）。",
    ],
    modelSd15Compatibility: [
        "SD1.5 compatibility is supported. Image quality has not been verified.", "SD1.5는 호환성만 지원합니다. 이미지 품질은 아직 검증되지 않았습니다.",
        "SD1.5は互換性のみサポートしています。画質は未検証です。", "SD1.5 仅提供兼容性支持，图像质量尚未验证。", "SD1.5 僅提供相容性支援，影像品質尚未驗證。",
    ],
    modelSplitLoader: [
        "This split model needs a loader configuration. Use its bundled checkpoint.", "분리형 모델에는 로더 설정이 필요합니다. 구성 요소를 포함한 체크포인트를 사용해 주세요.",
        "この分割モデルにはローダーの設定が必要です。各コンポーネントが一体化されたチェックポイントを使用してください。", "此分体模型需要配置加载器。请使用包含各组件的完整检查点。", "此分離式模型需要設定載入器。請使用包含所有元件的完整檢查點。",
    ],
    modelTextEncoder: [
        "Missing text encoder: {name}", "텍스트 인코더가 없습니다: {name}",
        "テキストエンコーダーが見つかりません: {name}", "缺少文本编码器：{name}", "缺少文字編碼器：{name}",
    ],
    modelVae: [
        "Missing VAE: {name}", "VAE가 없습니다: {name}",
        "VAEが見つかりません: {name}", "缺少 VAE：{name}", "缺少 VAE：{name}",
    ],
    modelInvalidHeader: [
        "Could not read model header ({kind}).", "모델 헤더를 읽을 수 없습니다 ({kind}).",
        "モデルのヘッダーを読み込めません（{kind}）。", "无法读取模型头信息（{kind}）。", "無法讀取模型標頭（{kind}）。",
    ],
};

function diagnosticText(code, params, fallback, t) {
    return Object.hasOwn(diagnosticMessages, code) ? t(code, params) : fallback;
}

export function modelMissingMessages(model, t) {
    return model.missing.map((fallback, index) => {
        const detail = model.missing_details?.[index];
        return diagnosticText(detail?.code, detail?.params, fallback, t);
    });
}

export function modelCapabilityNote(cap, t) {
    return diagnosticText(cap.note_code, undefined, cap.note, t);
}

export function wildcardErrorMessage(result, t, fallback) {
    return diagnosticText(result?.error_code, result?.error_params ?? {}, result?.error ?? fallback, t);
}
