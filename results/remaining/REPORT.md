## baselines: medians over 29 networks
```
                           kept_pct  max_oneway  max_roundtrip
t   design                                                    
1.5 hub_trees_1               83.63      367.99         162.38
    hub_trees_16              96.11       68.56          29.26
    hub_trees_4               93.32      120.13          49.83
    joint_oneway              96.20        1.50           1.43
    joint_roundtrip           90.16       15.80           1.50
    joint_roundtrip_cap2t     91.31        2.95           1.50
    static_mean_greedy        95.65        1.80           1.51
    union_hourly_greedy       96.49        1.49           1.41
2.0 hub_trees_1               83.63      367.99         162.38
    hub_trees_16              96.11       68.56          29.26
    hub_trees_4               93.32      120.13          49.83
    joint_oneway              91.99        1.99           1.92
    joint_roundtrip           84.59       33.69           2.00
    joint_roundtrip_cap2t     85.79        3.96           2.00
    static_mean_greedy        91.37        2.55           2.03
    union_hourly_greedy       93.80        1.99           1.90
3.0 hub_trees_1               83.63      367.99         162.38
    hub_trees_16              96.11       68.56          29.26
    hub_trees_4               93.32      120.13          49.83
    joint_oneway              87.03        2.99           2.84
    joint_roundtrip           78.37       46.82           3.00
    joint_roundtrip_cap2t     79.55        5.91           2.99
    static_mean_greedy        88.18        3.72           2.96
    union_hourly_greedy       89.93        2.97           2.61
```

## crisis: medians over 29 networks
```
                         kept_pct  sites_lost_pct  outbound_p95  return_p95  cycle_p95  cycle_max
t   design                                                                                       
1.5 fault_robust_oneway     98.64            0.00          1.00        1.00       1.00       1.10
    oneway                  96.20            0.02          1.01        1.01       1.01       1.66
    roundtrip               90.16            0.12          1.26        1.15       1.15       2.37
    roundtrip_cap2t         91.31            0.09          1.15        1.11       1.10       2.34
2.0 fault_robust_oneway     97.93            0.00          1.00        1.00       1.01       1.18
    oneway                  91.99            0.06          1.07        1.06       1.06       2.20
    roundtrip               84.59            0.33          1.59        1.36       1.35       3.64
    roundtrip_cap2t         85.79            0.23          1.31        1.25       1.21       3.15
3.0 fault_robust_oneway     96.86            0.01          1.01        1.01       1.02       1.30
    oneway                  87.03            0.20          1.25        1.21       1.18       2.98
    roundtrip               78.37            0.69          1.78        1.67       1.56       5.09
    roundtrip_cap2t         79.55            0.52          1.56        1.50       1.45       4.68
```

## runtime: seconds ~ arcs^slope (empirical, t = 2)
```
oneway  29  266--3131  2.96  [2.66, 3.80]  1561
roundtrip  29  266--3131  3.06  [2.48, 3.40]  1561
```
