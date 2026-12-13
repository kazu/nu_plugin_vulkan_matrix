# Nu のパイプラインでデータ分析と文章生成を行う

行列の変数には GPU 上のデータへの参照が入ります。行を選び、軸ごとに確率を計算し、最後に数値を取り出すまで、配列を Nu のリストに変換する必要はありません。

以下はリポジトリのルートから Nushell で実行します。このソースからビルドしたプラグインを登録し、`vulkan_matrix` を読み込んでください。デバイスは手元の GPU に合わせてください。モデルとファイルの例には Linux および [外部メモリの取り込みに対応した環境](file-io.md) が必要です。

```nu
let x = [[1 2 3] [3 2 1]] | vulkan matrix from-nu --device d0 --dtype f32
$x | vulkan matrix gather 0 [1 0] | vulkan matrix softmax | vulkan matrix into-nu
```

Nu のリストに戻す `into-nu` は、再帰が深くなりすぎないよう最大64軸までに制限しています。これを超える場合は、NPY の読み込み直後など行優先の連続配置の状態で `vulkan matrix reshape --flatten` で1次元にしてください。

## 演算を組み合わせる

以下の名前はすべて `vulkan matrix` に続けて指定します。軸と添字は 0 始まりです。

| 演算 | 使い方 |
|---|---|
| `permute axes` | 全軸の新しい順を整数リストで渡します。転置と同様にバッファを共有します。 |
| `slice axis start end` | start 以上、end 未満を GPU 上で連続配置にします。 |
| `gather axis indices` | 指定順に抽出し、重複も保持します。 |
| `concat axis rhs` | 指定軸に沿って連結します。他の軸、型、GPU は一致させます。 |
| `bmm rhs` | 両方とも 2 軸以上。末尾 2 軸を行列として掛け、先行軸を右揃えでブロードキャストします。 |
| `exp`、`sqrt`、`rsqrt`、`silu`、`gelu` | 要素ごとの指数、平方根、逆平方根、SiLU、tanh 近似 GELU です。 |
| `softmax` | デフォルトは最後の軸です。`--axis` で変更できます。最大値を引いてから指数を計算します。対象の軸が空ならエラーです。 |
| `argmax`、`top-k k` | ベクトルから最大の添字、または値の降順に k 個の添字を Nu に返します。同値は小さい添字優先で、NaN は除外します。候補が足りなければエラーです。top-k は k 回走査するため小さな k 向けです。 |

## 学習済みの小型モデルで試す

[karpathy/tinyllamas の stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) の重みと語彙を取得します。モデルは MIT ライセンスです。初回に重みを NPY に分けてモデルの隣に保存します。次回以降は生成済みのファイルを再利用するため、自分で管理しているディレクトリを使ってください。

```nu
let dir = mktemp -d
let source = 'https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K'
for file in [stories260K.bin tok512.bin] {
    http get --raw $'($source)/($file)' | save ($dir | path join $file)
}
nu examples/generate.nu $dir 'Once upon a time' --tokens 8 --device d0
```

この入力では `Once upon a time, there was a little girl` と生成します。これは英語の短い物語を学習した 5 層、最大 512 トークンのモデルを使う例です。別のモデルを使うには、そのモデルの構成と語彙に合わせて Nu 側を変更してください。

[層の処理](../examples/layers.nu) は RMSNorm、RoPE、因果マスク付きのグループ化クエリアテンション、SwiGLU を組み合わせています。[生成ループ](../examples/transformer.nu) はプロンプトをまとめて計算し、その後は各層のキーと値を GPU 上に保持して 1 トークンずつ処理します。通常は次のトークンの添字だけを読み戻します。`transformer generate` に `--trace` を付けると、戻り値の `logits` に各ステップの全出力スコアが入ります。

[重みの読み込み](../examples/stories.nu) で `stories load-model` に `--on-demand` を付けると、層を使うたびに重みを読み込みます。全層を保持する場合より転送が増えます。[チェックポイントの例](../tests/checkpoint.nu) は、同じ重みを使って途中のキーと値をファイルから復元し、続きの出力を一括計算と照合します。

上のスクリプトを呼び出す代わりに、Nu のモジュールを直接使うと両方のオプションを指定できます。

```nu
use examples/stories.nu
use examples/transformer.nu
let model = stories load-model $dir d0 --on-demand
transformer generate $model 'Once upon a time' 8 --trace | get logits | length
```

`transformer forward` に渡す履歴は空のリストか、全層で同じ履歴長のキーと値の組です。入力と合わせて最大512トークンです。

## ファイルを分割して集計する

上で保存した埋め込み行列を 64 行ずつ読み、各区間の合計だけを Nu に戻します。

```nu
let path = $dir | path join stories260K-npy embedding.npy
vulkan matrix npy-chunks $path --rows 64
| each {|part|
    vulkan matrix from-npy $path --device d0 --start $part.start --rows $part.rows --prefetch
    | vulkan matrix sum
}
| math sum
```

`npy-chunks` は位置と行数だけの表を返します。65,536 区間を超える場合は `--limit` と `--start` で表を分けてください。`--prefetch` は次の区間を OS に先読み要求します。効果はキャッシュの状態やストレージによって変わります。

Linux の [並行読込の計測例](../validation/benches/overlap.nu) は `nu validation/benches/overlap.nu --device d1` で実行できます。次の NPY ファイルを `open --raw | bytes length` で読み、OS のページキャッシュに載せる間に、別の行列の積と集計を行います。単一スレッドと2スレッドで読込開始時のキャッシュを空にして比較します。計測には `fadvise`、`fincore` と、プロセスごとの `drm-engine-gfx` を取得できる GPU が必要です。`overlap_lower_ns` は読込処理と GPU 稼働時間が重なる長さの下限です。SSD の実転送時間や `--prefetch` 単独の効果は測っていません。

`to-npy` の `--start` と `--total` で先頭軸に沿って順に書き込めます。途中のデータと確定行数は出力先に `.partial` を付けたディレクトリに保存され、最後の区間を書き終えると指定したパスに公開されます。同じ出力への書き手は一つにしてください。再開時は `npy-progress` が返す次の行から、同じ型・形状・総行数で続けます。完了後と未開始時は 0 を返します。[分割出力と再開の例](../tests/regions.nu) も参照してください。

公開直後に中断し、`.partial` に管理情報が残った場合も `npy-progress` は 0 です。既存の出力を新しい内容で置き換えるときは `--force --start 0` で始めます。`.partial` はプラグイン専用です。処理中に中身を変更したり、作業ファイルを別名でリンクしたりしないでください。

## 名前を指定して重みを読み込む

Linux では `from-safetensors path name --device d0` と `from-gguf path name --device d0` で、指定したテンソルだけを GPU に取り込みます。ヘッダー検査のためファイル全体を仮想アドレス空間にマップします。読込中や `--shared` の利用中はファイルの内容や長さを変えないでください。

両形式とも F32 と F64 に対応します。GGUF はリトルエンディアンの v3 に対応し、F16 と BF16 は選択しない場合だけ読み飛ばせます。その他の未対応の符号化を含む GGUF は拒否します。共有入力はドライバーの整列条件を満たす浮動小数の重みで利用できます。

GGUF の Q8_0 行列は `q8-multiply rhs` の右辺専用です。幅は 32 の倍数で、形状は出力幅、入力幅の順です。GPU には 32 要素ごとに 8 ビットの重み 32 個と f32 のスケール 1 個を置き、f32 のベクトルまたは行列を掛けます。共有入力は使えません。

次の例では先ほどのモデルの射影行列 30 個を変換します。埋め込み、正規化の重み、幅が 172 の射影は f32 のままです。

```nu
let q8 = $dir | path join projections.gguf
let weights = $dir | path join stories260K-npy
cargo run --locked --manifest-path validation/Cargo.toml --example quantize-stories -- $weights $q8
nu examples/generate.nu $dir 'Once upon a time' --tokens 8 --device d0 --q8 $q8
```
