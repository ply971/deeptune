param([string]$Model, [int]$Frames, [int]$Stride, [string]$Tokens, [int]$Batch)
# Full UCF101 (13,320 videos) feature extraction for the accuracy push; resumable: re-run skips finished videos.
Set-Location "C:\Users\Ahmed Magdy\CSCI555-Appendicitis-AI\deeptune\.claude\wt\embed-layers"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "C:\Users\Ahmed Magdy\CSCI555-Appendicitis-AI\deeptune\.venv\Scripts\python.exe"
$out = "D:\DeepTuneBenchmarks\cache\ucf101-split1-$Model-bf16"
$log = "D:\DeepTuneBenchmarks\tmp-accuracy\extract-$Model.log"
"START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
& $py -u extract_features.py --data "D:\DeepTuneBenchmarks\tmp-accuracy\split1-all.parquet" --out $out `
    --model_version $Model --snippet_frames $Frames --snippet_stride $Stride --cache_tokens $Tokens `
    --batch_size $Batch --precision bf16 *>> $log
"EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
