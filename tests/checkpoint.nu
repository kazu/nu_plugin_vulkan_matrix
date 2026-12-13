plugin use vulkan_matrix
use std/assert
use ../examples/stories.nu
use ../examples/transformer.nu
use ../examples/checkpoint.nu

def payload [tensor: any] {
    4 * ($tensor.shape | math product)
}

def main [dir: path, --device: string = 'd0'] {
    let full = do {
        let model = stories load-model $dir $device
        let ids = stories tokenize $model 'Once upon a time'
        let result = transformer forward $model $ids []
        let layers = $model.layers | each {|layer| $layer | values | each {|w| payload $w } | math sum }
        {
            logits: ($result.logits | vulkan matrix into-nu)
            next: ($result.logits | vulkan matrix argmax)
            ids: $ids
            fixed: ((payload $model.embedding) + (payload $model.rms_final))
            weights: ($layers | math sum)
        }
    }
    let model = stories load-model $dir $device --on-demand
    assert equal ($model.layers | length) 5
    for load in $model.layers { assert equal ($load | describe -d | get type) 'closure' }
    let cache = mktemp -d
    try {
        let prefix = $full.ids | first 3
        let suffix = $full.ids | skip 3
        assert error { checkpoint save-prefix $model [] $cache }
        checkpoint save-prefix $model $prefix $cache
        assert equal (ls $cache | length) 10
        assert error { checkpoint save-prefix $model $prefix $cache }
        assert error { checkpoint resume $model [] $cache }
        let result = checkpoint resume $model $suffix $cache
        let shorter = $result.cache.1.keys | vulkan matrix slice 0 0 3
        let mixed = $result.cache | update 1 {keys: $shorter, values: $shorter}
        assert error { transformer forward $model [1] $mixed }
        assert error { transformer forward $model [1] ($result.cache | first 4) }
        let long = vulkan matrix zeros 512 32 --device $device --dtype f32 | vulkan matrix reshape 512 4 8
        let filled = $result.cache | each { {keys: $long, values: $long} }
        assert error { transformer forward $model [1] $filled }
        let logits = $result.logits | vulkan matrix into-nu
        assert equal ($logits | length) 512
        assert equal $full.next 432
        assert equal ($result.logits | vulkan matrix argmax) $full.next
        let delta = $logits | zip $full.logits | each {|pair| $pair.0 - $pair.1 | math abs } | math max
        assert ($delta < 0.001)
        let kv = $result.cache | each {|entry|
            assert equal $entry.keys.shape [5 4 8]
            assert equal $entry.values.shape [5 4 8]
            (payload $entry.keys) + (payload $entry.values)
        } | math sum
        # Count f32 tensor payloads only. The split pass reads each layer twice.
        let saved = $kv * ($prefix | length) // ($full.ids | length)
        print ({
            next: $full.next
            max_abs_error: $delta
            resident_weight_bytes: ($full.fixed + $full.weights)
            split_weight_bytes: ($full.fixed + 2 * $full.weights)
            kv_saved_bytes: $saved
            kv_restored_bytes: $saved
        } | to nuon)
        $result.cache.0.keys | vulkan matrix to-npy ($cache | path join '0-keys.npy') --force
        assert error { checkpoint resume $model $suffix $cache }
    } catch {|e|
        rm -r $cache
        error make $e.raw
    }
    rm -r $cache
}
