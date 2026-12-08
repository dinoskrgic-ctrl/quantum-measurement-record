cd $(dirname "$0")
for N in 12 14 16 18; do for m in SYK4 GUE SYK6; do for s in 1 2 3; do
 T=$([ $N -le 12 ] && echo 1200 || ([ $N -le 14 ] && echo 2000 || ([ $N -le 16 ] && echo 3000 || echo 5000)))
 ns=$([ $N -le 16 ] && echo 300 || echo 150)
 python3 t13_floquet.py $N $m $s $T $ns; done; done; done
for m in SYK4 GUE; do python3 t13_floquet.py 20 $m 1 8000 96; done
