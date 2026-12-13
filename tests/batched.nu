plugin use vulkan_matrix
use std/assert

def product [lhs: any, rhs: any]: nothing -> any {
    $lhs | into matrix | matrix multiply ($rhs | into matrix) | matrix into-nu
}

let devices = vulkan matrix devices | get device
let device = $env.VM_GPU? | default ($devices | first)
let queries = [[[1 2 3] [4 5 6]] [[-1 0 2] [3 1 -2]]]
let weights = [[[1 2] [0 3] [1 1]] [[4 -1] [1 0] [2 2]] [[0 1] [1 0] [2 3]]]
let grid = $queries | each {|q| $weights | each {|w| product $q $w } }

let precise = [16777217 16777219] | vulkan matrix from-nu --device $device --dtype f64 --shape [2 1 1]
let unit = [[1]] | vulkan matrix from-nu --device $device --dtype f64
assert equal ($precise | vulkan matrix bmm $unit | vulkan matrix into-nu) [[[16777217.0]] [[16777219.0]]]

for dtype in [f32 f64] {
    let q = $queries | vulkan matrix from-nu --device $device --dtype $dtype
    let w = $weights | vulkan matrix from-nu --device $device --dtype $dtype
    let a = $queries.0 | vulkan matrix from-nu --device $device --dtype $dtype
    let b = $weights.0 | vulkan matrix from-nu --device $device --dtype $dtype
    assert equal ($a | vulkan matrix bmm $b | vulkan matrix into-nu) $grid.0.0
    assert equal ($q | vulkan matrix bmm $b | vulkan matrix into-nu) [$grid.0.0 $grid.1.0]
    assert equal ($a | vulkan matrix bmm $w | vulkan matrix into-nu) $grid.0

    # Independent batch and head axes, with one singleton on each side.
    let batches = $q | vulkan matrix reshape 2 1 2 3
    let heads = $w | vulkan matrix reshape 1 3 3 2
    let output = $batches | vulkan matrix bmm $heads
    assert equal $output.shape [2 3 2 2]
    assert equal $output.device $device
    assert equal $output.dtype $dtype
    assert equal ($output | vulkan matrix into-nu) $grid
    assert equal ($batches | vulkan matrix bmm $w | vulkan matrix into-nu) $grid

    # Read each head through a transposed view, then use a permuted batch axis.
    let keys = $q | vulkan matrix permute [0 2 1]
    let scores = $queries | each {|x| product $x ($x | into matrix | matrix transpose | matrix into-nu) }
    assert equal ($q | vulkan matrix bmm $keys | vulkan matrix into-nu) $scores
    let swapped = $output | vulkan matrix permute [1 0 2 3]
    let expected = $grid | each {|row| $row | each {|x| product $x $queries.0 } }
    assert equal ($swapped | vulkan matrix bmm $a | vulkan matrix permute [1 0 2 3] | vulkan matrix into-nu) $expected

    let empty = $q | vulkan matrix slice 0 0 0
    assert equal ($empty | vulkan matrix bmm $b).shape [0 2 2]
    assert equal ($a | vulkan matrix bmm ($w | vulkan matrix slice 0 0 0)).shape [0 2 2]
    let no_terms = $q | vulkan matrix slice 2 0 0
    let zeros = $no_terms | vulkan matrix bmm ($b | vulkan matrix slice 0 0 0)
    assert equal ($zeros | vulkan matrix into-nu) [[[0.0 0.0] [0.0 0.0]] [[0.0 0.0] [0.0 0.0]]]

    let vector = [1 2 3] | vulkan matrix from-nu --device $device --dtype $dtype
    assert error { $vector | vulkan matrix bmm $b }
    assert error { $a | vulkan matrix bmm $vector }
    assert error { $q | vulkan matrix bmm $a }
    assert error { $q | vulkan matrix bmm $w }
    assert error { $empty | vulkan matrix bmm $w }
    assert error { $q | vulkan matrix multiply $b }
    let other_dtype = if $dtype == 'f32' { 'f64' } else { 'f32' }
    let other = $weights.0 | vulkan matrix from-nu --device $device --dtype $other_dtype
    assert error { $q | vulkan matrix bmm $other }
    for peer in ($devices | where {|id| $id != $device }) {
        let foreign = $weights.0 | vulkan matrix from-nu --device $peer --dtype $dtype
        assert error { $q | vulkan matrix bmm $foreign }
    }
    assert equal ($q | vulkan matrix into-nu) $queries
}
print 'batched matrix checks passed'
