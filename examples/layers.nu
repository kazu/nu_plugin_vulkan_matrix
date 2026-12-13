# Load the vulkan_matrix plugin in the calling script before importing this module.

# Normalize each row of [tokens, width] and scale its channels by weight[width].
export def rmsnorm [weight: any, --epsilon: number = 1e-5] {
    let x = $in
    if ($x.shape | length) != 2 or $weight.shape != [$x.shape.1] or $epsilon <= 0 {
        error make {msg: 'RMSNorm requires a matrix, one weight per channel and positive epsilon'}
    }
    let inv = ($x * $x | vulkan matrix sum --axis 1
        | vulkan matrix scale (1.0 / $x.shape.1)
        | vulkan matrix add $epsilon | vulkan matrix rsqrt
        | vulkan matrix reshape $x.shape.0 1)
    $x * ($inv | vulkan matrix bmm ($weight | vulkan matrix reshape 1 $x.shape.1))
}

# Build one table for all query/key heads and layers in this position range.
export def rotations [
    start: int, length: int, width: int
    --device: string = 'd0', --dtype: string = 'f32', --theta: number = 10000.0
] {
    if $start < 0 or $length < 1 or $width < 2 or $width mod 2 != 0 or $theta <= 0 {
        error make {msg: 'RoPE requires nonnegative positions, positive length, even positive width and positive theta'}
    }
    let pairs = $width // 2
    let frequencies = 0..<$pairs | each {|i| $theta ** (-2.0 * $i / $width) }
    $start..<($start + $length) | each {|pos|
        $frequencies | each {|freq|
            let c = $pos * $freq | math cos
            let s = $pos * $freq | math sin
            [[$c $s] [(0.0 - $s) $c]]
        }
    } | vulkan matrix from-nu --device $device --dtype $dtype --shape [$length 1 $pairs 2 2]
}

# Rotate adjacent pairs of a [tokens, heads, width] query or key tensor.
export def rope [rotation: any] {
    let x = $in
    let s = $x.shape
    if ($s | length) != 3 or $s.2 mod 2 != 0 or $rotation.shape != [$s.0 1 ($s.2 // 2) 2 2] {
        error make {msg: 'RoPE table must match the token count and head width'}
    }
    $x | vulkan matrix reshape $s.0 $s.1 ($s.2 // 2) 1 2
    | vulkan matrix bmm $rotation | vulkan matrix reshape ...$s
}

# Query rows correspond to the final positions in the supplied KV history.
export def attention [keys: any, values: any] {
    let query = $in
    let q = $query.shape
    let k = $keys.shape
    if (($q | length) != 3 or ($k | length) != 3 or $k != $values.shape
        or $q.0 > $k.0 or $q.2 != $k.2 or $k.1 == 0 or $q.1 mod $k.1 != 0) {
        error make {msg: 'Expected [tokens, heads, width] and matching KV history with one KV head per query group'}
    }
    let kt = $keys | vulkan matrix reshape $k.0 $k.1 1 $k.2 | vulkan matrix permute [1 2 3 0]
    let vt = $values | vulkan matrix reshape $k.0 $k.1 1 $k.2 | vulkan matrix permute [1 2 0 3]
    let scores = ($query | vulkan matrix reshape $q.0 $k.1 ($q.1 // $k.1) 1 $q.2
        | vulkan matrix bmm $kt | vulkan matrix scale (1.0 / ($q.2 | math sqrt)))
    let causal = if $q.0 == 1 {
        $scores
    } else {
        let past = $k.0 - $q.0
        let mask = (0..<$q.0 | each {|i|
            0..<$k.0 | each {|j| if $j <= $past + $i { 0.0 } else { -inf } }
        } | vulkan matrix from-nu --device $query.device --dtype $query.dtype --shape [$q.0 1 1 1 $k.0])
        $scores | vulkan matrix add $mask --broadcast
    }
    $causal | vulkan matrix softmax | vulkan matrix bmm $vt
    | vulkan matrix reshape $q.0 ($q.1 * $q.2)
}

# Project against [output, input] rows. Packed weights remain compressed.
export def project [weight: any] {
    let x = $in
    if $weight.dtype == q8_0 {
        $x | vulkan matrix q8-multiply $weight
    } else {
        $x | vulkan matrix bmm ($weight | vulkan matrix transpose)
    }
}

# SwiGLU with the original [output, input] projection matrices.
export def ffn [w1: any, w2: any, w3: any] {
    let x = $in
    let gate = $x | project $w1 | vulkan matrix silu
    let up = $x | project $w3
    $gate * $up | project $w2
}
