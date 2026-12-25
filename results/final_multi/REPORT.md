## spanner: median over 18 networks
```
               kept_pct  forced_pct  worst_oneway
t   method                                       
1.5 anyhour       90.98       88.05         13.16
    oneway        96.21       96.10          1.49
    roundtrip     90.30       86.37         13.70
2.0 anyhour       85.56       76.44         24.46
    oneway        92.29       91.14          1.99
    roundtrip     84.75       73.76         29.14
3.0 anyhour       79.64       58.29         39.06
    oneway        87.14       82.82          2.99
    roundtrip     78.43       55.46         41.54
```

## disc: median over 18 networks
```
                kept_pct  random_disc_violation_pct
t   method                                         
1.5 cover_2rho    100.00                       0.00
    no_fault       96.27                      10.32
    node_discs     98.58                       1.28
2.0 cover_2rho    100.00                       0.00
    no_fault       92.65                      27.98
    node_discs     97.89                       2.61
3.0 cover_2rho    100.00                       0.00
    no_fault       88.56                      51.10
    node_discs     96.95                       3.92
```
