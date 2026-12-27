## spanner: median over 1 networks
```
               kept_pct  forced_pct  worst_oneway
t   method                                       
1.5 anyhour       88.29       86.31          9.15
    oneway        94.05       93.87          1.49
    roundtrip     86.49       82.25          9.15
2.0 anyhour       80.36       65.23         18.04
    oneway        89.28       88.65          1.99
    roundtrip     78.38       58.65         18.04
3.0 anyhour       72.25       41.35         17.23
    oneway        81.89       75.95          2.99
    roundtrip     70.45       31.89         28.36
```

## disc: median over 1 networks
```
                kept_pct  random_disc_violation_pct
t   method                                         
1.5 cover_2rho    100.00                       0.00
    no_fault       94.14                      36.46
    node_discs     98.92                       1.04
2.0 cover_2rho    100.00                       0.00
    no_fault       90.09                      55.73
    node_discs     98.74                       1.56
3.0 cover_2rho    100.00                       0.00
    no_fault       84.32                      80.21
    node_discs     98.74                       1.56
```
