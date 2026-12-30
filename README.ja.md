# RS MultiCharacter Sampler

ComfyUIでキャラクターごとのプロンプト・LoRA・領域を設定し、1つのサンプラーで生成します。座標・枠・マスク・3Dシーンで各キャラクターの配置を誘導できます。

[English](README.md) · [한국어](README.ko.md) · [ドキュメント](docs/README.md) · [変更履歴](CHANGELOG.md) · [リリース](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [Thanks to everyone using my code](#thanks-to-everyone-using-my-code)

**[1.5.5](docs/releases/release-1.5.5.md)** GGUF・FP8 の領域 LoRA 適用を修正 · FLUX.3 のテキストキャッシュと参照画像の併用に対応 · CUDA ストリームとメモリ管理を改善

**[1.5.4](docs/releases/release-1.5.4.md)** YOLO 検出モデル（`.pt`・`.pth`）の読み込み前に静的検査を実施 · カタログ掲載ファイルの SHA-256 を照合

**[1.5.3](docs/releases/release-1.5.3.md)** SnapRef MOSS v4.1 · キャラクターと画風の強度を個別に調整 · [SnapRef 画像付きガイド](docs/snapref-mix.md)

[ワークフロー一覧](examples/README.md) · [ソース構成](src/README.md) · [実験資料](docs/README.md#validation-reports)

<details>
<summary>以前の主な変更点 (1.1.31–1.3.0)</summary>

**[1.3.0](docs/releases/release-1.3.0.md)** 第2シードの初期ノイズを SLERP または線形補間で混合できます。強さの初期値は 0 です。

**[1.2.9 Hangeul](docs/releases/release-1.2.9.md)** では NVIDIA SM120 と Triton の環境で MOSS Image BF16 の生成も高速化します。既存のワークフローで Model Boost を有効にしてください。

**[1.2.8 Hangeul](docs/releases/release-1.2.8.md)** では、異なるランクや SnapRef を組み合わせた Anima のトークン LoRA を最大 10 スロットまで高速化します。参照を使わない旧ワークフローも参照画像なしで実行できます。

**[1.2.7 Hangeul](docs/releases/release-1.2.7.md)** では、Anima Cosmos の CFG 共有チェックに失敗しても、両方の条件を計算した結果が元の出力とビット単位で一致すれば Boost を継続できます。INT8 Fast の Stochastic モードなど、対応する LoRA 環境でテキスト K/V を再利用できます。

**[1.2.6 Hangeul](docs/releases/release-1.2.6.md)** では、Comfy Kitchen INT8 アテンションを有効にしたまま、Anima Cosmos の両方の CFG 入力が一致するときに計算を共有できます。BF16 モデルと対応する INT8 モデルで利用できます。Turbo は CFG 1 ではもともと片方のみを計算します。

**[1.2.5 Hangeul](docs/releases/release-1.2.5.md)** では、サンプリング終了後に ComfyUI コンソールの `[RS Anima Boost]` の行で、実際に使われた高速化機能や Cosmos が CFG 計算を共有できなかった理由を確認できます。

**[1.2.4 Hangeul](docs/releases/release-1.2.4.md)** では、動的 VRAM と標準 LoRA を併用する場合でも、Anima Cosmos の CFG 入力が一致すればテキストキャッシュなしで計算を共有できます。RTX 4070 Ti SUPER で両方のプロンプトを空にして 1278 × 1600 の原稿を着色したところ、20 ステップのサンプリング時間が v1.2.3 の 33.82 秒から 18.80 秒に短縮されました。

**[1.2.3 Hangeul](docs/releases/release-1.2.3.md)** では NVIDIA Ada GPU 向けに Anima の BF16 演算を最適化しました。RTX 4070 Ti SUPER で動的 VRAM と着色 LoRA を有効にし、空または短いプロンプトで測定したところ、Anima Turbo の処理速度が v1.2.2 比で 4.4～5.5% 向上しました。

**[1.2.2 Hangeul](docs/releases/release-1.2.2.md)** では、KSampler と両方の RS サンプラーで [Anima Cosmos 参照](docs/anima-cosmos.md) を使って原稿を着色できます。モデルブーストは CFG の入力が一致するときに重複計算を減らします。SnapRef、Role K/V、Reference Frame の処理も改善しました。

**[1.2.1 Hangeul](docs/releases/release-1.2.1.md)** では、右下の操作ボタンに重なっていた RS Workspace の固定ボタンを削除しました。キャンバスの空白部分を右クリックして開けます。

**[1.2.0 Hangeul](docs/releases/release-1.2.0.md)**では [RS Universal Compression Streaming](docs/compression.md) を追加しました。対応モデルを `.comp.safetensors` に可逆圧縮し、専用ノードで読み込めます。[Krea 2 INT8 の例](examples/compression/krea2-int8-2048.json)

**[1.1.33 Hangeul](docs/releases/release-1.1.33.md)** では、Anima で対応する内蔵 Kitchen INT8・SOL 選択ノードとモデルブーストを併用できます。5 スロット用の設定 2 種を含む 13 組のワークフローで、ブーストの有無を比較できます。

**[1.1.32 Hangeul](docs/releases/release-1.1.32.md)** では MOSS FITQ の KSampler 高速化と MiniMax H3 の変調演算の最適化（試験対応）を追加しました。FITQ モデル 4 種の測定結果とワークフロー 7 種を公開しています。FITQ モデルには [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) が別途必要です。

**[1.1.31 Hangeul](docs/releases/release-1.1.31.md)** では KSampler 用の **RS Universal Model Boost** と RS サンプラー用の領域キャッシュを追加しました。Anima では [SnapRef v3](docs/image-reference.md#snapref-v3) の2人モードとアダプターの自動ダウンロードを利用できます。

</details>

## ワークフローのダウンロード

- **2人用の基本例。** 共通シーンと2人分のプロンプトを入力し、位置を調整します。 [AnimaワークフローJSON](examples/modular/two-characters-anima.json) · [設定手順](#ワークフローから始める)
- **5人用オールインワン。** RS TIPO Native、人物別のLoRAと3Dポーズを1つのRS段階的解像度サンプラーにまとめた例です。Anima 2BとLLLiteで、5人が輪になって床のカメラを見下ろす構図を試せます。 [英語の図解ガイド・ワークフローJSON・PNGのZIP](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5-EN.zip) · [韓国語ラベルのJSON](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5.json)

5人用ワークフローには、Anima LLLiteに対応したComfyUI、RS MultiCharacter Sampler 1.1.16、RS TIPO Native 0.2.15、ワイルドカード用のImpact Packが必要です。ZIPを展開し、モデル設定と各機能の画面は `guide.html` で確認してください。 [RS TIPO Native](https://github.com/raspie10032/ComfyUI_RS_TIPO_Native/releases/tag/v0.2.15) · [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)

## アプリ画面を開く — RS Workspace（実験）

**1.1.0以降の本パッケージに同梱。別アプリのインストールは不要です。**

1. ComfyUI-Managerで **RS MultiCharacter Sampler** を **1.2.1以降**に更新します。Git版は拡張フォルダー内で `git pull --ff-only`。
2. **ComfyUIサーバーを再起動**し、通常のComfyUIページで **Ctrl+Shift+R**（macOS: **Cmd+Shift+R**）を押します。
3. キャンバスの空白部分を右クリックし、**RS モデルワークスペース（試験版）** を選択します。拡張コマンドに対応している場合は **編集** メニューからも開けます。
4. 左側でインストール済みモデルを選ぶと、ローダー・初期設定・機能経路が切り替わります。プロンプトと配置を編集し、**生成**を押します。
5. **ノードグラフ**で実際のワークフローへ戻ります。通常のワークフローは別タブに保持されます。

RS Workspace は ComfyUI の言語設定に従います。メニュー、マスク編集ツール、操作メッセージは日本語・英語・韓国語・中国語（簡体字・繁体字）に対応しています。[英語ガイド](docs/app-workspace.md) · [韓国語の全機能ガイド](docs/app-workspace.ko.md)。基本モデルは別途必要です。メニュー項目が見つからない場合はバージョン、サーバー再起動、強制再読み込み、拡張の有効化を確認してください。重複インストールは避けてください。

## 主な機能

![LoRAなしのAnima 2人生成例](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-result.png)

**サンプリング。** ComfyUIのサンプラーとスケジューラーを使用します。段階的解像度ノードで `start_scale` を1.0未満にすると、小さい解像度から始めてサンプリング中にLanczosで拡大します。開始倍率を下げると処理時間を短縮できる場合があり、細部や構図が変わることがあります。 [段階的解像度の使い方](docs/progressive-resolution.md)

**カメラ視点:** [RS 統合カメラ制御](docs/camera-control.md) で統合 LoRA、42視点カメラと LoRA、視点タグのいずれかを選びます。方向・高さ・距離・ランダム視点をノード内で調整し、領域の拡縮・回転・平面透視変換を選べます。生成される3D姿勢はモデルに依存します。

**カメラ機能の参考元:** [Animaカメラタグ補助](https://arca.live/b/aiart/179423561) / `ComfyUI-KR-Camera-Control`（原典表記：`ComfyUI_bsk_UI` / 灰暗x）。[参考範囲とクレジット](THIRD_PARTY_NOTICES.md#camera-control-references)。

Krea 2のキャラクターLoRAのトークンルーティング手法を共有した **Larve_X** さんと、SnapRef Moss PRE1を公開した **Thomas_Shelby** さんに感謝します。[Krea 2の原文](https://arca.live/b/aiart/190906450) · [SnapRef Mossの原文](https://arca.live/b/aiart/190909611)

**3D配置とポーズ誘導（実験）。** 3Dエディターから人物ごとのシルエットを番号付き領域に投影します。`pose_control=auto` ではAnima 2B（LLLite）、Krea 2 Turbo（身体キーポイント）、MOSS-Image SFT（人物別の色と深度）に対応するポーズアダプターも使えます。`masks_only` を選ぶか、対応するアダプターがないAnima 2.9BやSDXLを使う場合は配置領域のみを使います。 [3Dポーズの設定と制限](docs/pose3d.md#experimental-pose-adapter-path)

**画像 → 3D（実験）:** 3Dポーズノードに1人の画像をドロップすると、自動推定後にエディターが開きます。半身画像の比率と範囲を維持。グループ編集中は選択人物だけを置換します。初回にSAM 3D Body（2.83GB、別途SAM License）を取得。[使い方](docs/pose3d.md#import-another-image-while-editing)。

- 共通の場面と人物別の文章を分け、**キャラクター・文字を合計10領域まで**設定します。
- 人物別LoRAを指定し、座標・枠・外部マスク・番号別のマスク描画で配置します。
- カラーOpenPose PNG・JSON・`POSE_KEYPOINT`から編集可能な人物マスクを作成します。
- 元の人物プロンプトと対応するLoRAを使い、検出領域を部分補正します。
- PNG/WebPに生成情報を保存し、画像ローダーから復元します。

座標やマスクはプロンプトの適用領域を誘導します。正確な人数・同一性・姿勢・綴りはモデルに依存します。[画像参照](docs/image-reference.md)も**実験的に対応していますが非推奨**です。対応するキャラクターLoRAがあれば優先してください。

**Anima画像参照（実験機能）。** 番号別の画像参照ノードで SnapRef v2a、Reference Frame v2、Role Ref KV v2/v3 を選べます。いずれも2Bと2.9Bに対応します。2BではSnapRefとReference Frame v2を3DポーズLLLiteと併用できます。[使い方と対応範囲](docs/image-reference.md#anima-reference-methods)

**[Anima Cosmos 参照](docs/anima-cosmos.md)** で漫画のページ全体を着色できます。RS の通常・段階的サンプラーでは VAE Encode を `cosmos_reference` に接続します。KSampler では **RS Anima Cosmos Reference** を使います。どちらの例も外部の Cosmos ノードなしで Model Boost を使えます。

## インストールと更新

ComfyUI-Managerで **RS MultiCharacter Sampler** を検索するか、[Comfy Registry](https://registry.comfy.org/publishers/raspie10032/nodes/comfyui-rs-multicharacter-sampler)からインストールします。パッケージIDは `comfyui-rs-multicharacter-sampler` です。

Gitの場合は **`ComfyUI/custom_nodes` 内で**実行します。

```sh
git clone https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler.git
```

更新はManager、または既存のGitインストール先で `git pull --ff-only` を使用します。導入・更新後は **ComfyUIを再起動し、ブラウザーを再読み込み**してください。同じ拡張を重複して配置しないでください。

Python **3.11以上**とTorch・NumPy・Pillowが必要です。ComfyUI本体が選択したモデルに標準対応している必要があります。拡散モデル・対応するテキストエンコーダー・VAEは別途用意してください。Load CLIPに `krea2` や `moss_image` がなければ、本体とPython環境を更新します。[互換性と検証バージョン](docs/compatibility.md)

追加機能には個別の準備が必要です。

| 機能 | 準備 |
| --- | --- |
| ローカルディテイラー | Managerで **ComfyUI-Impact-Pack**・**ComfyUI-Impact-Subpack** を導入し、ComfyUIのPythonで `requirements-detailer.txt` をインストールします。SAMは任意です。選択した検出・タグ付け用カタログモデルがない場合は実行時に取得します。 |
| 画像参照・実験的 | Animaは参照フレーム、Krea 2はIdentity Edit v2、FLUXはネイティブ参照です（FLUX.1はKontextが必要）。MOSS-Image Base では SnapRef Moss PRE1 も使えます。ComfyUIのPythonで `requirements-reference.txt` をインストールします。有効な参照での生成時に追加モデルを取得する場合があります。OFF・強度0では読み込みません。[方式と制限](docs/image-reference.md) |

## ワークフローから始める

[役割別Anima 2人ワークフロー](examples/modular/two-characters-anima.json)を読み込むか、下の表からモデルに合う例を選びます。UIでは通常のJSONを使用し、`-api.json` はAPIクライアント用です。[元のワークフローPNG](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-workflow.png)をキャンバスにドロップすることもできます。

1. ローダーで導入済みの **MODEL・CLIP・VAE** を選びます。Anima例のLoad CLIPタイプは `stable_diffusion` です。
2. STRING文章ノードを **RS Character Prompt** の番号別入力に接続し、各人物の外見・動作を書きます。場面・画風・総人数はサンプラーの共通プロンプト、除外内容は共通ネガティブに記入します。
3. **RS Character Position** で配置します。X/Yは0～1、左上が `(0, 0)` です。Prompt・LoRA・Positionの同じ番号が同じ人物を指します。
4. 組み立てノードを **RS Finalize Character Pipe** でまとめ、`character_pipe` 出力を **RS MultiCharacter Sampler** に接続します。LoRA・Positionは任意で、Finalizeまでの役割ノードは任意の順序にできます。
5. **モデル系統プリセット → プリセットを適用** を選び、解像度とモデル固有の設定を確認して実行します。プリセットはサンプリング・領域設定をコピーします。モデル・LoRA・文章・配置・解像度・シードは別途指定してください。

自動保存先は `output/RS_MultiCharacter/` です。PNG・可逆WebP・非可逆WebPに生成情報を保存します。編集用ワークフローも埋め込む場合は、ComfyUI標準の **Save Image** を使用してください。

[役割別入力ガイド](docs/modular-characters.md) · [プリセット値](docs/model-presets.md) · [Animaのサンプラー比較](docs/sampler-combinations.md)

## モデルと使用例

**RS NAIとの互換接続:** 両方を更新すると、キャラクター・コンテキストパイプ、検出統合ローダー、タガーを相互接続できます。プロンプトと座標を共有し、ローカルのマスク・LoRAと各バックエンドの設定を往復時に保持します。[動作と制限](docs/shared-nai-context.md)。

以下は各例の開始設定であり、全モデル・場面の品質を保証しません。FLUXは変種ごとのワークフローを使用してください。

| モデル系統 | ワークフロー | 開始設定・範囲 |
| --- | --- | --- |
| **Anima** | [2人の例](examples/modular/two-characters-anima.json) | 基本例。対応エンコーダーとQwen Image VAEを使用。既定ペアはEuler ancestral / SGM uniformです。 |
| **SDXL / Illustrious** | [2人の例](examples/basic/two-characters-sdxl.json) · [人物LoRA](examples/character-lora/illustrious.json) | Load CheckpointからMODEL・CLIP・VAEを取得。基本例は30ステップ・CFG 5.5・Euler ancestral / normalです。[検証した派生モデルと制限](docs/validation/sdxl-validation.md) |
| **FLUX.1 / 2 / 3** | [モデル別の例](examples/flux) | Dev・Schnell・Kleinを含みます。[検証した組み合わせ](docs/validation/flux-validation.md) |
| **Krea 2 Turbo** | [2人の例](examples/basic/two-characters-krea2.json) · [人物LoRA](examples/character-lora/krea2.json) | 8ステップ・CFG 1・Euler / simple。Qwen3-VL 4B（`krea2`）+ Qwen Image VAE。CFG 1では共通ネガティブは適用されません。 |
| **MOSS-Image SFT** | [基本](examples/basic/two-characters-moss.json) · [8ステップLoRA](examples/moss-8step/two-cfg3.json) | 基本は50ステップ・CFG 3・Euler / simple。Qwen3.5 9B（`moss_image`）+ Flux2 VAE。[8ステップ設定](docs/moss-8step.md)には別の加速LoRAが必要です。 |
| **SD1.5・実験的・不安定** | [2人の例](examples/basic/two-characters-sd15.json) | 実行は確認済みですが、人数・外見の分離は不安定です。[試験と制限](docs/validation/sd15-validation.md) |

Krea 2・MOSSの領域生成は実験的対応です。MOSSは通常のComfyUI CFGを使用し、公式パイプラインのネガティブ分岐におけるレイヤー22のスキップは行いません。[モデルファイルと検証範囲](docs/validation/krea-moss-validation.md)

## キャラクターLoRAとアダプター

**RS Character LoRA** で番号別のファイル・モデル強度・CLIP強度を選びます。サンプラー前の通常のComfyUI LoRAローダーは全体に適用されます。チェックポイントとアダプターのモデル構造・次元が一致する必要があります。

- **Precision** が既定です。LoRA設定ごとに独立した予測を計算し、対応する場合は小行列の最適化を使います。
- **Normal** は対応するAnima・SDXL線形LoRAのレイヤー計算を共有し、固定の領域重みを使います。
- **Token** はレイヤー計算を共有し、RS領域内でキャプションへの注意に応じてLoRAを画像トークンごとに調整します。Krea 2・Anima・MOSS・SDXLとFLUXの対応する線形層で使用できます。Tokenを適用できず、選択した画像参照方式でPrecisionが使える場合は、Precisionに切り替えて生成情報に理由を記録します。
- **LoRA・LoCon/Tucker・DoRA・LoHa/DoHa・LoKr/DoKr・GLoRA・OFT/BOFT・IA³・形状が一致するdiff/setパッチ**に対応します。MOSS INT8・FP8のQ/K/V部分適用LoRAも処理します。複雑な形式は時間と一時メモリーを多く使う場合があります。

**GGUF:** 別途インストールした **ComfyUI-GGUF** ローダーのMODELを接続します。圧縮した重みを保持して人物別LoRAを適用します。FLUXでNormalを選ぶとPrecisionに切り替わります。[導入方法と検証範囲](docs/gguf-compatibility.md)

**ネイティブ量子化:** 対応モデル系列のFP8・INT8圧縮重みを保持し、接続したローダーの演算で人物別LoRAを適用します。利用できるカーネルと画質は量子化モデル・ComfyUI・GPUによって異なります。[形式・検証範囲・制限](docs/quantization-compatibility.md)

**T-LoRA・GLoKr・その他の独自テンソル・レイヤー形状を変更するパッチは、このアダプター経路の対応範囲外です。** モデル・CLIPの制限と数値検証は[形式ガイド](docs/adapter-formats.md)を参照してください。[LoRA設定](docs/regional-lora.md) · [モード比較](docs/validation/shared-lora-experiment.md) · [人物LoRAの検証組み合わせ](docs/validation/character-lora-matrix-20261021.md)

## モデル高速化

Blackwell 向け FlashAttention 2 カーネルパッチの記事をきっかけに、RS でも出力をビット単位で維持しながら生成を高速化できるか検証しました。元記事の筆者に感謝します。 [元記事](https://arca.live/b/hypernetworks/190995511)

RS MultiCharacter Sampler または Progressive Sampler の **モデル高速化**（`anima_boost`）をオンにします。RS Workspace の生成設定からも変更できます。既定値はオフです。標準の `KSampler` では、`Load Diffusion Model → RS 汎用モデル高速化 → KSampler` の順に `MODEL` を接続します。

**PyTorch 領域キャッシュ**は GPU 固有の命令を使いません。CUDA 以外のデバイスや ROCm では、モデル高速化を有効にすると RS サンプラーが自動でこの経路を選びます。Anima のテキストマスクや FLUX・MOSS・Krea 2 の領域インデックスなどを再利用できます。通常の KSampler には適用されません。モデルと PyTorch のデバイス対応が必要です。CPU の小さなテンソルと NVIDIA GPU 2 台で検証しました。AMD と Apple の GPU は未検証です。診断用に `RS_BOOST_TORCH_ONLY=1` を設定すると RS 専用カーネルを無効にできます。

**NVIDIA 向けの共通カーネル**には、64 ビット版の Linux または Windows、CUDA 対応の PyTorch、BF16 をハードウェアで処理できる NVIDIA GPU（SM 8.0 以上）が必要です。RS は GPU 向けに最適化したコンパイル済みカーネルを優先します。該当するものがない場合、PTX 8.7 対応のドライバーが同梱の PTX を実行時にコンパイルします。Triton や CUDA Toolkit の追加インストールは不要です。

カーネルが使えない場合やビット単位の比較で差が出た場合は、その演算だけ通常の処理に戻ります。実機での検証は Linux 上の RTX 4070 Ti SUPER と RTX 5060 Ti に限られます。[Anima の Linux 測定結果](docs/releases/release-1.1.22.md)

BF16 Anima 2B では AdaLN を高速化し、画像トークン数が 1,536～16,384 の場合に領域セルフアテンションの高速化を試みます。対応する Token LoRA では、画像の Q/K/V・出力投影と FFN の投影を融合し、キャプションのスコアを CUDA Graph で計算します。投影の融合は正の CFG 行 1 つと最大 2 つのランク 32 加算 LoRA に対応します。実際に使われたカーネルは `generation_info` に記録されます。

テキスト条件と投影の重みが同じ間は、1 回のサンプリング内でテキスト K/V 投影を再利用します。

## 配置・マスク・部分補正

**RS Character Position** で番号を選び、点・枠・マスクを移動・拡縮します。外部MASKは **RS Character Mask**、下絵に直接描く場合は **RS Character Mask Drawing** を使います。下絵は表示専用です。[マスクの使い方と例](docs/character-masks.md)

**人物2人 + 単語1つ**は3スロットを使い、2人を `character`・点、文字を `text`・枠に設定します。文字行のSTRINGには実際の単語を接続し、LoRAはNoneにします。物体には `character`・枠と物体の説明を使います。`layout_method=regional` を選び、MOSSネイティブ配置では全領域に枠が必要です。[混合配置例](examples/epsilon) · [物体例](examples/epsilon/objects) · [配置ガイド](docs/regional-layout.md)

**RS OpenPose Masks (Experimental)** は概略の人物マスクを生成します。骨格自体はモデルに入力しません。部位名による誘導は既定OFFでAnima・SDXLに対応します。**RS Character Interaction** の追加分離保持はAnima・SDXL・実験的SD1.5で重ならない領域に適用します。正確な関節や接触は保証しません。[入力・プレビュー・制限](docs/openpose-mask-guides.md) · [ポーズ例](examples/openpose)

部分補正は[生成 + ディテイラー例](examples/detailer/two-characters-detailer-anima.json)から始めてください。画像・人物パイプ・同じMODEL/CLIP/VAEを **RS MultiCharacter Detailer** に接続し、**RS Detection Combine Loader**・**RS Character Tagger Loader** を追加します。顔SEGM・WD ViT v3・denoise **0.25** が開始点です。タグ付けは元の人物文章を選択するために使い、推定タグを補正文章に追加しません。人物の割り当て報告を確認してください。[実行検証と制限](docs/validation/detailer-validation.md)

## 画像から生成設定を復元

元のPNG/WebPを **RS MultiCharacter Load Image** で開き、人物パイプをサンプラーに接続します。人物設定と共通のポジティブプロンプトは画像から読み込みます。画像の共通ネガティブはサンプラーに入力したネガティブと組み合わせます。**use_image_settings** を有効にするとシード・解像度・サンプリング・領域設定も復元します。プリセットや現在のノード設定を使う場合は無効にします。

モデル・LoRA・CLIP・VAEは明示的に接続してください。メタデータから自動取得・読み込みは行いません。画像参照には元画像の再接続が必要です。これは文章とシードによる再生成で、マスクimg2imgはディテイラーが別途行います。NAI V4形式の人物キャプションは読み込めますが、NAIのサンプリング設定をローカルで再現する機能ではありません。[メタデータと復元範囲](docs/architecture.md)

## ノード一覧

表示名・選択案内・ヘルプはComfyUIの英語・韓国語・日本語・簡体字中国語・繁体字中国語設定に従います。

| ノード | 用途 |
| --- | --- |
| Character Prompt / LoRA / Position / Finalize Character Pipe | 番号別の設定を組み立て、最終パイプを作成します。 |
| Character Mask / Mask Drawing | 外部マスクの接続と番号別の描画。 |
| RS 3D Pose Masks（実験） | 3Dシーンから人物別のシルエットを作り、対応モデルのポーズを誘導します。 |
| OpenPose Masks (Experimental) / Character Interaction | ポーズ由来の領域作成と重なり周辺の分離設定。 |
| Image Reference (Experimental · Not Recommended) | 人物番号に参照画像を関連付けます。 |
| MultiCharacter Sampler / Load Image | 生成と保存設定の復元。 |
| RS Progressive Resolution Sampler / RS Unified Camera Control | 段階的に解像度を上げるか、カメラ視点を指定します。 |
| MultiCharacter Detailer / Detection Combine Loader / Character Tagger Loader | 人物の検出・照合・部分補正。 |
| MultiCharacter Prompts・旧形式 | 既存ワークフロー用の統合入力。新規作成には役割別ノードを使ってください。 |

## 制限とトラブルシューティング

- 実行ごとに画像1枚、入力は最大10スロットです。密な配置や交差する小物では人物の重複・欠落・属性混合・パネル分割が発生する場合があります。人物1人では画面全体を使うため、その点を動かしても人物の位置は固定できません。
- キャラクターパイプに個別ネガティブがある場合、その枠のマスク内だけで共通ネガティブに追加します。空欄なら共通ネガティブのみを使います。時間によって変化するテキスト条件は非対応です。
- SD2・インペイント/Refinerチェックポイント・FLUX Fill/Control・外部ControlNet/attentionパッチは領域サンプラーの対応範囲外です。任意の画像参照機能には別途、方式と制限があります。
- サンプラーは **1～10000ステップ・CFG 0～100** に対応します。プリセットはモデルを自動識別せず、品質も保証しません。モデル別の例から始めてください。
- 復元には元の画像メタデータと同じアセット・互換環境が必要です。SNSなどでメタデータが削除される場合があります。自動保存は無関係なEXIF・GPS・カメラ情報を保持しません。
- 不具合は拡張・本体のバージョン、正確なチェックポイント・LoRAのバージョン、ワークフローJSONとエラー全文を添えて[報告](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues)してください。

[ドキュメントと検証の索引](docs/README.md)では実生成、アダプター数値試験、CPU・CI互換性検査を区別しています。

## Thanks to everyone using my code

| プロジェクト | サンプラーの使い方 |
| --- | --- |
| [chang-nagato-meng/createpicture](https://github.com/chang-nagato-meng/createpicture) | 2 人を左右または上下に配置し、[それぞれにプロンプトと LoRA を指定します](https://github.com/chang-nagato-meng/createpicture/blob/c0789c4f8dc22d6c6ac5fe6eff068fb1a1440b3f/auto_gen.py#L585-L624)。 |
| [BoltBlue121/dsh-moss-draw](https://github.com/BoltBlue121/dsh-moss-draw) | RS の位置指定ノードとサンプラーをつなぐ [MOSS-Image の 2 人用ワークフロー](https://github.com/BoltBlue121/dsh-moss-draw/blob/f761c6854de74f70c47c23911d1faf4489cc65fc/plugin/templates/characters.json#L200-L261) |
| [loliRuriruri/gemmastudio](https://github.com/loliRuriruri/gemmastudio) | [Anima](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/main.js#L2483-L2525) と [MOSS-Image](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/moss-workflow.js#L153-L195) で 2〜6 人を左から順に配置します。 |
| [KeLuoVs/lu-lora-picker](https://github.com/KeLuoVs/lu-lora-picker) | 段階的に解像度を上げるサンプラーで、[2 人のうち 1 人だけにキャラクター LoRA を適用します](https://github.com/KeLuoVs/lu-lora-picker/blob/903160c1977742edb53250ddfdb7c6f106d16ae3/lib/generate.js#L197-L226)。 |
| [guaideyak/ST-BaiBai-Image](https://github.com/guaideyak/ST-BaiBai-Image) | [漫画の絵コンテから人物ごとの説明と領域を RS スロットに割り当てる処理](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/src/backends/rsLayout.ts#L137-L161) · [Anima ワークフロー](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/examples/rs-multicharacter-anima-api.json#L112-L131) |
| [mhbzhy-lost/yugang](https://github.com/mhbzhy-lost/yugang) | [Anima 2.9B の 2 人用ワークフロー](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/src/tools/draw/backends/anima2.9b/multi.json#L286-L295) · [RS サンプラーにマスク付き img2img を追加するパッチ](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/experiments/anima-interaction-v1/patches/rs-img2img.patch#L167-L185) |

**ビルドと 3D 素材**

- [nasburi/mugi-comfyui-video](https://github.com/nasburi/mugi-comfyui-video) · [特定のコミットの RS を Docker イメージに組み込み](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/Dockerfile.rs#L17-L23)、[CI でノードの登録を確認します](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/.github/workflows/build-rs.yml#L34-L51)。
- [joykst96/comfyui-kludge](https://github.com/joykst96/comfyui-kludge) · 3D ポーズ用の MHR 人体メッシュが見つからない場合は、[RS 同梱のメッシュも探します](https://github.com/joykst96/comfyui-kludge/blob/dba098377c20e664ff86b7f849fd9e00a9204d96/pose3d.py#L39-L42)。

## 開発とライセンス

Torch・NumPy・Pillowを導入した環境で、リポジトリのルートから実行します。

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
node tests/test_ui.cjs
```

ネイティブ統合試験には `RS_MC_TEST_COMFYUI` にComfyUIのパスを指定します。JavaScript UI試験と本体・OSの組み合わせは[CI設定](.github/workflows/tests.yml)を参照してください。

GPL-3.0-only。[COPYING](COPYING) · [第三者に関する通知](THIRD_PARTY_NOTICES.md) · [ソースの系譜](docs/source-lineage.json)
