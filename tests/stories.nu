plugin use vulkan_matrix
use std/assert
use ../examples/stories.nu

def main [dir: path, --device: string = 'd0'] {
    let model = stories load-model $dir $device
    assert equal $model.embedding.shape [512 64]
    assert equal $model.embedding.dtype f32
    assert equal ($model.layers | length) 5
    assert equal $model.layers.0.wk.shape [32 64]
    assert equal $model.layers.4.w2.shape [64 172]
    assert equal ($model.layers.0.wk | vulkan matrix into-nu | get 0.0) 0.2161301076412201
    assert equal ($model.rms_final | vulkan matrix into-nu | first) 2.4583089351654053
    assert equal (stories tokenize $model '') [1]
    assert equal (stories tokenize $model 'Once upon a time') [1 403 407 261 378]
    assert equal (stories tokenize $model 'é漢') [1 410 485 233 191 165]
    assert equal (stories decode $model 1 403) ('Once' | encode utf-8)
    assert equal (stories decode $model 403 407) (' upon' | encode utf-8)
    assert equal (stories decode $model 1 410) 0x[]
    assert equal (stories decode $model 410 3) 0x[00]
    assert equal (stories decode $model 410 258) 0x[ff]
    let bytes = [233 191 165] | each {|id| stories decode $model 410 $id } | bytes collect
    assert equal ($bytes | decode utf-8) '漢'
    print 'TinyStories weight and tokenizer checks passed'
}
