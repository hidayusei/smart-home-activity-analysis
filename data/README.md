# データ

## 発表済みの集計値

`published_comparison.csv` は飛田ほか（2026）G-37、p.5 表4から選んだ4条件の公表値を収めています。1行は1転移方向・1条件。sourceは学習元、targetは転移先、roleは方向内での固定基準または比較条件です。macro_f1・accuracy・weighted_f1は各学習seedで算出してから平均した値、macro_f1_sdはseed間の標本標準偏差です。training_seedsは学習の反復数です。CSVの桁数は紙面に合わせました。図には平均値を使っています。[出典論文](https://kansai.ipsj.or.jp/record/pdf/2026/G-37.pdf)

## 元研究のセンサデータ

Washington State University のCASASデータセット一覧にMilanとArubaが掲載されています。公式一覧が現在案内するZenodoレコードはCC BY 4.0で、提供者はCookほかのCASAS論文の引用を求めています。研究で使用した版から現行配布版へのファイル形式・ラベル修正の同一性は確認していません。今回のコードの動作確認には実データの取得は不要です。[CASAS公式一覧](https://casas.wsu.edu/datasets/) ／ [提供者の配布ページと利用条件](https://zenodo.org/records/15708568) ／ [CASAS論文](https://doi.org/10.1109/MC.2012.328)

元データを参照する場合は配布元から直接取得し、例えば `data/local/` の下に置いてください。このディレクトリはGit管理から除外しています。`src/evaluation.py` に渡せるのは、学習元・転移先・手法・学習seed・区間ID・評価用正解・予測の7列を持つ整形済みの表です。生ログをそのまま扱うインターフェースではありません。必要な列と呼び方は[人工例のNotebook](../notebooks/02_scoring_example.ipynb)を参照してください。

人工例の採点関数には元行動名と共通クラスの対応表を明示的に渡します。未登録の元行動名はエラーで検出します。CASAS生ログを正規化し、未知の元行動名を処理する工程は実装の対象外です。
