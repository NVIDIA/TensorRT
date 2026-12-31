---
name: 2026_05_28_07_08_00_argmax-output-accuracy-diagnosis-margin-analysis
time: 2026-05-28 07:08:00
description: When optimization produces large maxdiff on ArgMax/classification outputs, check margin at flip positions - if 90%+ flips at margin<1.0, the error is from model uncertainty not optimization.
---

# Diagnosing Large maxdiff on ArgMax/Classification Outputs

## Problem

When investigating model output accuracy after optimization, raw `maxAbsDiff` values can be misleading. For example:
- a 13-class logits output: maxdiff=4.0 looks catastrophic
- a mixed ArgMax + Softmax output: maxdiff=7.0 looks even worse

But deeper analysis reveals these are ArgMax/classification outputs where the model itself is uncertain.

## Diagnosis Method

For outputs with large maxdiff, perform this analysis:

```python
# 1. Check if output contains class labels or logits
unique_vals = np.unique(tensor.flatten()[:100000])
is_integer = np.allclose(tensor, np.round(tensor))

# 2. For logit outputs - check margin at flip positions
base_cls = np.argmax(base_logits, axis=class_dim)
test_cls = np.argmax(test_logits, axis=class_dim)
flip_mask = base_cls != test_cls
flip_count = flip_mask.sum()

# 3. At flip positions, check baseline prediction confidence
for each flip position:
    sorted_logits = np.sort(logits_at_position)[::-1]
    margin = sorted_logits[0] - sorted_logits[1]  # top1 - top2 gap

# 4. For ArgMax integer outputs - break down by channel type
# e.g., an output with ArgMax channels (0-1), binary channels (2,4,5), softmax channels (6-21)
for ch_group in channel_groups:
    group_maxdiff = diff[channel_group].max()
    group_mean_diff = diff[channel_group].mean()
```

## Example Results (MSDA optimization, upstream feature maxdiff=0.015)

**13-class logits output** ([1,13,480,128]):
- 963/61440 positions (1.57%) have class flips
- 92.5% of flips occur where baseline margin < 1.0 (uncertain predictions)
- 36% of flips where margin < 0.1 (nearly tied classes)

**ArgMax + Softmax output** ([1,22,1200,400]):
- ArgMax channels: maxdiff=7.0 (index flip), mean_diff=0.006
- Softmax channels: maxdiff=0.062, mean_diff=0.001 (excellent)
- Only 0.013% of elements have diff > 1.0

## Conclusion

Large maxdiff on classification/ArgMax outputs does NOT indicate algorithm error when:
- The upstream feature error is small (0.015 on absmax=6.0 = 0.24%)
- Class flips occur predominantly at low-confidence positions
- Non-ArgMax channels (softmax, regression) have small errors
- The flip rate is low (<5% of positions)

## When to Apply

When model outputs include ArgMax, classification logits, or other discontinuous operations, and large maxdiff values appear after optimization that only introduces small upstream feature differences.
