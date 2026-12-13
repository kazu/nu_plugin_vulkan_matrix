use transformer.nu

def cache-file [dir: path, index: int, field: string] { $dir | path join $'($index)-($field).npy' }

# Use a new directory per prefix and resume with the same model and weights.
export def save-prefix [model: record, prefix: list<int>, dir: path] {
    if ($prefix | is-empty) or ($prefix | length) >= 512 {
        error make {msg: 'A resumable prefix needs 1 to 511 tokens'}
    }
    if not (ls $dir | is-empty) {
        error make {msg: 'Use an empty checkpoint directory'}
    }
    let result = transformer forward $model $prefix []
    for layer in ($result.cache | enumerate) {
        for field in [keys values] {
            $layer.item | get $field | vulkan matrix to-npy (cache-file $dir $layer.index $field)
        }
    }
}

# Restore each layer's f32 keys and values directly from the NPY mappings.
export def resume [model: record, suffix: list<int>, dir: path] {
    let device = $model.embedding.device
    let cache = $model.layers | enumerate | each {|layer|
        [keys values] | each {|field|
            let path = cache-file $dir $layer.index $field
            let tensor = vulkan matrix from-npy $path --device $device
            {field: $field, tensor: $tensor}
        } | transpose -ird
    }
    let n = $cache.0.keys.shape.0
    if ($suffix | is-empty) or $n + ($suffix | length) > 512 {
        error make {msg: 'Require a nonempty suffix within the 512-token context'}
    }
    for layer in $cache {
        for tensor in ($layer | values) {
            if $tensor.dtype != 'f32' or $tensor.shape != [$n 4 8] {
                error make {msg: 'Inconsistent KV checkpoint'}
            }
        }
    }
    transformer forward $model $suffix $cache
}
