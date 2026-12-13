# karpathy/tinyllamas, stories260K at 0bd21da7698eaf29a0d7de3992de8a46ef624add.
# Callers must run "plugin use vulkan_matrix" before importing this module.

const shapes = {
    rms_att: [64], wq: [64 64], wk: [32 64], wv: [32 64], wo: [64 64]
    rms_ffn: [64], w1: [172 64], w2: [64 172], w3: [172 64]
}

def prepare-weights [dir: path] {
    let cache = $dir | path join 'stories260K-npy'
    if ($cache | path exists) { return $cache }
    let data = open --raw ($dir | path join stories260K.bin) | collect
    if ($data | hash sha256) != 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696' {
        error make {msg: 'Unexpected stories260K.bin checksum'}
    }
    let stage = $dir | path join $'stories260K-(random uuid)'
    mkdir $stage
    try {
        # Seven little-endian i32 parameters, then f32 arrays grouped by weight.
        # The trailing precomputed RoPE tables are unused by llama2.c.
        mut offset = 28
        let arrays = {embedding: [512 64], ...$shapes, rms_final: [64]}
        for entry in ($arrays | transpose name dims) {
            let dims = $entry.dims | str join ', '
            let dict = $"{'descr': '<f4', 'fortran_order': False, 'shape': (char lparen)($dims),(char rparen), }"
            let header = 0x[93 4e 55 4d 50 59 01 00 76 00] | bytes add --end ($dict | fill -w 117 -a l | encode utf-8) | bytes add --end 0x[0a]
            let size = 4 * ($entry.dims | math product)
            let names = if $entry.name in $shapes {
                0..<5 | each {|i| $'($i)-($entry.name)' }
            } else { [$entry.name] }
            for name in $names {
                let file = $stage | path join $'($name).npy'
                $header | save --raw $file
                $data | bytes at $offset..<($offset + $size) | save --raw --append $file
                $offset += $size
            }
        }
        mv $stage $cache
    } catch {|err|
        rm -r $stage
        error make $err
    }
    $cache
}

# Load the fixed 260K model. Projection matrices have shape [output input].
export def load-model [dir: path, device: string, --q8: path, --on-demand]: nothing -> record {
    let tok = open --raw ($dir | path join tok512.bin) | collect
    if ($tok | hash sha256) != '037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312' {
        error make {msg: 'Unexpected tok512.bin checksum'}
    }
    # Skip max token length. MessagePack decodes big-endian f32 and short UTF-8 strings.
    mut offset = 4
    mut vocab = []
    for id in 0..<512 {
        let score = $tok | bytes at $offset..<($offset + 4) | bytes reverse | bytes add 0x[ca] | from msgpack
        let length = $tok | bytes at ($offset + 4)..<($offset + 8) | into int -e little
        $offset += 8
        let piece = $tok | bytes at $offset..<($offset + $length) | bytes add ($length | into binary -c) | bytes add 0x[d9] | from msgpack
        $offset += $length
        $vocab = ($vocab | append {id: $id, piece: $piece, score: $score})
    }
    let cache = prepare-weights $dir
    let load = {|i|
        $shapes | items {|name, _|
            let weight = if $q8 != null and $name in [wq wk wv wo w1 w3] {
                let w = vulkan matrix from-gguf $q8 $'($i)-($name)' --device $device
                if $w.dtype != q8_0 or $w.shape != ($shapes | get $name) {
                    error make {msg: $'Unexpected Q8_0 projection ($i)-($name)'}
                }
                $w
            } else {
                vulkan matrix from-npy ($cache | path join $'($i)-($name).npy') --device $device
            }
            {name: $name, weight: $weight}
        } | transpose -ird
    }
    let layers = 0..<5 | each {|i|
        if $on_demand { {|| do $load $i } } else { do $load $i }
    }
    {
        embedding: (vulkan matrix from-npy ($cache | path join embedding.npy) --device $device)
        layers: $layers
        on_demand: $on_demand
        rms_final: (vulkan matrix from-npy ($cache | path join rms_final.npy) --device $device)
        vocab: $vocab
        ids: ($vocab | select piece id | transpose -ird)
    }
}

# Add BOS and merge the highest-scoring adjacent pair, keeping the first tie.
export def tokenize [model: record, prompt: string]: nothing -> list<int> {
    if $prompt == '' { return [1] }
    let vocab = $model.vocab
    let ids = $model.ids
    mut tokens = [1 ($ids | get ' ')]
    for ch in ($prompt | split chars) {
        let id = $ids | get -o $ch
        if $id != null {
            $tokens = ($tokens | append $id)
        } else {
            let bytes = $ch | encode utf-8
            for i in 0..<($bytes | bytes length) {
                $tokens = ($tokens | append (($bytes | bytes at $i..$i | into int) + 3))
            }
        }
    }
    loop {
        mut best: any = null
        for i in 1..<(($tokens | length) - 1) {
            let left = $tokens | get $i
            let right = $tokens | get ($i + 1)
            let id = $ids | get -o (($vocab | get $left | get piece) + ($vocab | get $right | get piece))
            if $id == null { continue }
            let score = $vocab | get $id | get score
            if $best == null or $score > $best.score {
                $best = {index: $i, id: $id, score: $score}
            }
        }
        if $best == null { break }
        $tokens = ($tokens | update $best.index $best.id | drop nth ($best.index + 1))
    }
    $tokens
}

# Concatenate the binary pieces before decoding UTF-8 so a character may span tokens.
export def decode [model: record, previous: int, token: int]: nothing -> binary {
    if $token >= 3 and $token <= 258 { return (($token - 3) | into binary -c) }
    let piece = $model.vocab | get $token | get piece
    if $previous == 1 and ($piece | str starts-with ' ') {
        return ($piece | str substring 1.. | encode utf-8)
    }
    $piece | encode utf-8
}
