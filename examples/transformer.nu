use stories.nu
use layers.nu *

# Process the full prompt or just the tokens following the cached prefix.
export def forward [model: record, input: list<int>, cache: list] {
    let n = $input | length
    let start = if ($cache | is-empty) { 0 } else { $cache.0.keys.shape.0 }
    if $n == 0 or $start + $n > 512 {
        error make {msg: 'Require nonempty input within the 512-token context'}
    }
    if not ($cache | is-empty) and ($cache | length) != ($model.layers | length) {
        error make {msg: 'Expected one KV pair per layer'}
    }
    for layer in $cache {
        for tensor in [$layer.keys $layer.values] {
            if $tensor.dtype != 'f32' or $tensor.shape != [$start 4 8] {
                error make {msg: 'Inconsistent KV history'}
            }
        }
    }
    let angles = rotations $start $n 8 --device $model.embedding.device --dtype f32
    mut x = $model.embedding | vulkan matrix gather 0 $input
    mut updated = []
    for item in ($model.layers | enumerate) {
        let w = if ($model.on_demand? | default false) { do $item.item } else { $item.item }
        let h = $x | rmsnorm $w.rms_att
        let project = {|weight heads|
            $h | project $weight | vulkan matrix reshape $n $heads 8
        }
        let query = do $project $w.wq 8 | rope $angles
        let k = do $project $w.wk 4 | rope $angles
        let v = do $project $w.wv 4
        let history = if $start == 0 {
            {keys: $k, values: $v}
        } else {
            let prev = $cache | get $item.index
            {
                keys: ($prev.keys | vulkan matrix concat 0 $k)
                values: ($prev.values | vulkan matrix concat 0 $v)
            }
        }
        $updated = ($updated | append $history)
        let context = $query | attention $history.keys $history.values | project $w.wo
        let residual = $x + $context
        $x = $residual + ($residual | rmsnorm $w.rms_ffn | ffn $w.w1 $w.w2 $w.w3)
    }
    let last = if $n == 1 { $x } else { $x | vulkan matrix slice 0 ($n - 1) $n }
    let logits = ($last | rmsnorm $model.rms_final
        | project $model.embedding | vulkan matrix reshape 512)
    {cache: $updated, logits: $logits}
}

# Only --trace downloads full logits. KV history belongs to this request.
export def generate [model: record, prompt: string, tokens: int, --no-cache, --trace] {
    let initial = stories tokenize $model $prompt
    if $tokens < 0 or ($initial | length) > 512 {
        error make {msg: 'Require a nonnegative token count and at most 512 input tokens including BOS'}
    }
    mut cache = []
    mut ids = []
    mut logits = []
    mut previous = $initial | last
    mut suffix = 0x[]
    for step in 0..<$tokens {
        if ($initial | length) + $step > 512 { break }
        let input = if $no_cache { $initial ++ $ids } else if $step == 0 { $initial } else { [$previous] }
        let result = forward $model $input $cache
        if not $no_cache { $cache = $result.cache }
        let next = $result.logits | vulkan matrix argmax
        if $trace {
            $logits = ($logits | append [($result.logits | vulkan matrix into-nu)])
        }
        if $next == 1 { break }
        $ids = ($ids | append $next)
        $suffix = ($suffix | bytes add --end (stories decode $model $previous $next))
        $previous = $next
    }
    {text: ($prompt + ($suffix | decode utf-8)), ids: $ids, logits: $logits}
}
