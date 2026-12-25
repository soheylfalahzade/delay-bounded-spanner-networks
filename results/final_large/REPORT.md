## spanner: median over 11 networks
```
               kept_pct  forced_pct  worst_oneway
t   method                                       
1.5 anyhour       89.88       86.16         13.42
    oneway        96.17       95.95          1.50
    roundtrip     88.90       83.90         22.20
2.0 anyhour       82.74       72.66         29.66
    oneway        91.89       88.50          2.00
    roundtrip     81.75       70.86         38.08
3.0 anyhour       77.99       59.58         43.68
    oneway        83.94       78.50          2.99
    roundtrip     77.09       55.86         77.50
```

## disc: median over 11 networks
```
                kept_pct  random_disc_violation_pct
t   method                                         
1.5 cover_2rho    100.00                       0.00
    no_fault       96.28                      16.16
    node_discs     98.86                       0.51
2.0 cover_2rho    100.00                       0.00
    no_fault       92.51                      31.09
    node_discs     98.18                       2.51
3.0 cover_2rho    100.00                       0.00
    no_fault       86.72                      61.66
    node_discs     96.73                       2.51
```
