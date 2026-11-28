# SoccerMaster Broadcast Replay

放送クリップをSoccerMasterとQwen3-VL-8B-Instructで解析し、俯瞰ピッチとタイムラインを生成します。サイトの「動画を選ぶ」で解析に使った動画を選ぶと、地図と同じ時刻で再生できます。

## 再生

Colabで推論を実行し、出力された `broadcast-replay.zip` を `dist/` に展開してください。推論結果が揃ったら、Pythonの標準ライブラリだけでサイトを起動できます。

```sh
python3 scripts/serve.py
```

[http://127.0.0.1:3000](http://127.0.0.1:3000) を開きます。イベントを押すと候補の対応時刻に移動します。選手トラックを選ぶと、Qwenが判定に使った時刻へ移動し、選手を地図で強調します。「推論情報」からモデル、追跡サンプル数、推論ログを確認できます。

デモ映像は SoccerNet GSR 2024 の validation split の `SNGS-021` です。画像フレームから入力動画を作るには、FFmpegを用意して以下を実行します。元映像をWebサイトに同梱しない場合は、動画選択で解析に使ったファイルを指定します。

```sh
python3 scripts/fetch_broadcast.py --split valid --sequence SNGS-021 --seconds 30 --output inputs/SNGS-021.mp4
```

ローカル動画のSHA-256を照合して、違う映像の誤同期を防ぎます。FFmpegのバージョンによって再生成ファイルのバイト列が異なる場合があります。その場合は、そのファイルを入力にリプレイを再生成するか、解析時の元ファイルを選んでください。

## Colab

`SoccerMaster_Broadcast_Replay.ipynb` をColabで開き、GPUランタイムを選択します。セルを上から実行すると取得またはアップロードした映像を処理し、サイト一式の `broadcast-replay.zip` を作ります。手元の映像には `INPUT_MODE = "upload"` を指定します。`START_SECONDS` と `DURATION_SECONDS` で最大300秒の連続区間を指定できます。入力の試合記録・選手名・追跡座標・イベント表は必要ありません。

Colab用ノートブックは推論コードを含みます。SoccerMasterとQwenを別プロセスで実行し、T4向けにQwenをNF4・FP16でロードします。ColabのGPUの割り当てはアカウントごとに変わります。ワークスペースのCPUで同じモデルを検証した経路は、公式Qwen3-VLのQ4_K_M GGUFとQ8_0ビジョンプロジェクターです。llama-serverをポート8091で起動し、モデルのエイリアスを `Qwen/Qwen3-VL-8B-Instruct` に設定してから、`python scripts/classify_qwen.py --work work --backend llama` を実行します。CPUで位置データを作る場合は `analyse_video.py` に `--device cpu --no-mixed-precision` を指定できます。

コードを更新した後はノートブックを再生成します。

```sh
python3 scripts/make_colab.py
```

## 入出力と表示の根拠

| 段階 | 処理 | 出力 |
| --- | --- | --- |
| `analyse_video.py` | SoccerMasterの公開重みで人物・ランドマーク・ラインを検出し、選手位置を地図に投影。ボールはCOCO SSDLiteで検出 | `observations.json` と選手・場面の切り抜き |
| `classify_qwen.py` | Qwen3-VL-8B-Instructで背番号・役割を読み、場面のイベント・スコア表示を確認 | `qwen.json` |
| `export_broadcast.py` | 同じ動画から得られた結果を照合し、選手・位置・イベント候補を保存 | `dist/data/broadcast/match.json`、位置データ、`run.json` |

背番号は映像からの推定です。ユニフォームの色が大きく異なる切り抜きが同じトラックに含まれる場合、背番号の表示を控えます。チームA・Bはユニフォーム色で推定したグループです。カメラのカットをまたいで座標を補間しません。ピッチを特定できない、あるいは選手やボールが映っていない場合、該当するマーカーは消えます。イベント候補には使ったモデルと範囲を記録します。SoccerMasterの区間分類しか得られない場合、ジャンプ先はその区間の開始位置です。

処理を段階ごとに確認する場合は、各スクリプトの `--help` を参照してください。入力動画を共有できる場合は、書き出しに `--include-video` を付けると動画をサイトに同梱できます。

## 検証と出典

`npm test` で映像時刻と再生時刻の変換、カット間の補間、イベントとOCRの採用条件を検証します。Python側のテストには Pillow が必要です。リプレイを生成すると、データ形式と推論モデルも検証します。推論の記録は生成された `run.json` にあります。

- [SoccerMasterの論文](https://arxiv.org/abs/2512.11016) · [公式コード](https://github.com/haolinyang-hlyang/SoccerMaster) · [公開重み](https://huggingface.co/xleprime/SoccerMaster)
- [SoccerNet GSR 2024](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024) · [SoccerNetのデータ利用条件](https://www.soccer-net.org/data)
- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [公式GGUF重み](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF)
