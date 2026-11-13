param([string]$Lane)
# Accuracy push: train heads on the cached V-JEPA 2 / SigLIP features. Split = grouper study seed0 grouped split
# (train/val group-disjoint inside the official split-1 train list; test = official split-1 test, scored once per run).
Set-Location "C:\Users\Ahmed Magdy\CSCI555-Appendicitis-AI\deeptune\.claude\wt\embed-layers"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$py = "C:\Users\Ahmed Magdy\CSCI555-Appendicitis-AI\deeptune\.venv\Scripts\python.exe"
$sp = "D:\DeepTuneBenchmarks\results\ucf101-grouper-leakage01\seed0\splits\grouped\data_splits_20261105_0527"
$res = "D:\DeepTuneBenchmarks\results\ucf101-accuracy01"
$cache = "D:\DeepTuneBenchmarks\cache"
$runs = @{
  'A' = @(
    @('vjepa-attn',   'vjepa2_vitl', 'attentive_probe', @('--num_epochs','20')),
    @('vjepa-linear', 'vjepa2_vitl', 'linear_probe',    @('--num_epochs','20'))
  )
  'B' = @(
    @('siglip-attn',   'siglip', 'attentive_probe', @('--num_epochs','20')),
    @('siglip-linear', 'siglip', 'linear_probe',    @('--num_epochs','20'))
  )
}
New-Item -ItemType Directory -Force $res | Out-Null
foreach ($r in $runs[$Lane]) {
  $name, $model, $head, $extra = $r
  $out = "$res\$name"
  $log = "$res\$name.log"
  "START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
  & $py -u train_feature_head.py --features "$cache\ucf101-split1-$model-bf16" --train_df "$sp\train_split.parquet" `
      --val_df "$sp\val_split.parquet" --test_df "$sp\test_split.parquet" --out $out --head $head --num_classes 101 `
      --fixed-seed @extra *>> $log
  "EXIT $LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
}
