param([string]$Model)
# Splits 2 and 3 with the recipe fixed on split 1: linear heads, 20 epochs, fixed seed. One lane per backbone.
Set-Location "C:\Users\Ahmed Magdy\CSCI555-Appendicitis-AI\deeptune\.claude\wt\embed-layers"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "C:\Users\Ahmed Magdy\CSCI555-Appendicitis-AI\deeptune\.venv\Scripts\python.exe"
$short = @{ 'vjepa2_vitl' = 'vjepa'; 'siglip' = 'siglip' }[$Model]
foreach ($s in 2, 3) {
  $sp = (Get-ChildItem "D:\DeepTuneBenchmarks\results\ucf101-accuracy-splits\split$s" -Directory -Filter 'data_splits_*' | Select-Object -Last 1).FullName
  $res = "D:\DeepTuneBenchmarks\results\ucf101-accuracy-split$s"
  New-Item -ItemType Directory -Force $res | Out-Null
  $log = "$res\$short-linear.log"
  "START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
  & $py -u train_feature_head.py --features "D:\DeepTuneBenchmarks\cache\ucf101-split1-$Model-bf16" `
      --train_df "$sp\train_split.parquet" --val_df "$sp\val_split.parquet" --test_df "$sp\test_split.parquet" `
      --out "$res\$short-linear" --head linear_probe --num_classes 101 --num_epochs 20 --fixed-seed *>> $log
  "EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
}
