plugin use vulkan_matrix
use std/assert
use ../examples/stories.nu
use ../examples/transformer.nu

def check-logits [actual: list, expected: list] {
    assert equal ($actual | length) 8
    assert equal ($expected | length) 8
    mut maximum = 0.0
    for pair in ($actual | zip $expected) {
        assert equal ($pair.0 | length) 512
        assert equal ($pair.1 | length) 512
        for score in ($pair.0 | zip $pair.1) {
            let error = $score.0 - $score.1 | math abs
            assert ($error < 0.001)
            if $error > $maximum { $maximum = $error }
        }
    }
    $maximum
}

def main [dir: path, --device: string = 'd0', --reference: path] {
    let model = stories load-model $dir $device
    let prompt = 'Once upon a time'
    let cached = transformer generate $model $prompt 8 --trace
    assert equal $cached.ids [432 383 286 261 376 298 315 421]
    assert equal $cached.text 'Once upon a time, there was a little girl'
    let full = transformer generate $model $prompt 8 --trace --no-cache
    assert equal $cached.ids $full.ids
    assert equal $cached.text $full.text
    print ({cache_max_abs_error: (check-logits $cached.logits $full.logits)} | to nuon)
    if $reference != null {
        let rows = open --raw $reference | from nuon | skip 4
        assert equal ($rows | each {|row| $row.0 | into int }) $cached.ids
        let expected = $rows | each {|row| $row | skip 1 }
        print ({
            cached_cpu_max_abs_error: (check-logits $cached.logits $expected)
            full_cpu_max_abs_error: (check-logits $full.logits $expected)
        } | to nuon)
    }
    # A second request on the same weights starts at position zero.
    let other = transformer generate $model '' 2
    assert equal $other.logits []
    let again = transformer generate $model $prompt 2
    assert equal $again.ids ($cached.ids | first 2)
    assert equal (transformer generate $model $prompt 0).text $prompt
    assert error { transformer generate $model $prompt (-1) }

    # llama2.c greedy generation stops immediately on this prompt.
    let stop = 0..<8 | each { 'The end.' } | str join ' '
    let ended = transformer generate $model $stop 2 --trace
    assert equal ($ended.logits | length) 1
    assert equal $ended.text $stop
    assert equal $ended.ids []
}
