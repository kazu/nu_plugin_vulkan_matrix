plugin use vulkan_matrix
use std/assert
use ../examples/stories.nu
use ../examples/transformer.nu

def main [dir: path, q8: path, --device: string = 'd0', --rounds: int = 0] {
    let model = stories load-model $dir $device
    let mixed = stories load-model $dir $device --q8 $q8
    for layer in $mixed.layers {
        for name in [wq wk wv wo w1 w3] {
            let w = $layer | get $name
            assert equal $w.dtype q8_0
            assert equal $w.shape.1 64
        }
        assert equal $layer.w2.dtype f32
    }
    let prompt = 'Once upon a time'
    let reference = transformer generate $model $prompt 8 --trace
    let actual = transformer generate $mixed $prompt 8 --trace
    assert equal $reference.ids [432 383 286 261 376 298 315 421]
    assert equal $actual.ids $reference.ids
    assert equal $actual.text $reference.text
    let logits = $actual.logits | flatten
    assert equal ($logits | length) 4096
    let errors = $logits | zip ($reference.logits | flatten) | each {|pair| $pair.0 - $pair.1 | math abs }
    # Fixed TinyStories fixture, 4096 scores. Baseline max 0.164, mean 0.0271.
    assert (($errors | math max) < 0.2)
    assert (($errors | math avg) < 0.035)
    print ({
        ids: $actual.ids
        text: $actual.text
        max_abs_error: ($errors | math max)
        mean_abs_error: ($errors | math avg)
    } | to nuon)
    for i in 0..<$rounds {
        let order = if $i mod 2 == 0 { [f32 q8] } else { [q8 f32] }
        for dtype in $order {
            let weights = if $dtype == f32 { $model } else { $mixed }
            let elapsed = timeit {
                let result = transformer generate $weights $prompt 8
                assert equal $reference.ids $result.ids
            }
            print ({round: $i, dtype: $dtype, ns: ($elapsed | into int)} | to nuon)
        }
    }
}
