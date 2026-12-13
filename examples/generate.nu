plugin use vulkan_matrix
use stories.nu
use transformer.nu

def main [dir: path, prompt: string, --tokens: int = 8, --device: string = 'd0', --q8: path] {
    let model = if $q8 == null {
        stories load-model $dir $device
    } else {
        stories load-model $dir $device --q8 $q8
    }
    transformer generate $model $prompt $tokens | get text
}
