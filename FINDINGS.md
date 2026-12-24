# Numbers and findings

The performance numbers this project produced, and what the finished tablebases say
about chess. They cover all 145 endgames with up to 5 pieces, kings included.

## Performance numbers

| | |
|---|---|
| Perft (correctness) | startpos→6 = 119,060,324 nodes, Kiwipete→5 = 193,690,690, exact vs the Chess Programming Wiki |
| Move generation | ~21 M nodes/s (perft, single-threaded, `-O3 -march=native`) |
| Search | ~3.5 M nodes/s alpha-beta (flat-array TT, quiescence) |
| GPU kernel speedup | 17.2× naive→optimized (9,872 ms → 575 ms on KQKR, RTX 4090), each step re-gated bit-exact |
| GPU vs CPU | ~9.4× faster than the fastest CPU solver here (single-threaded, stores every move); ~1,096× faster than the same memoryless sweep single-threaded on CPU (RTX 4090) |
| Needed work | 7.3× to 21.8× fewer updates than the sweep does would be enough, on three 4-piece endgames (`tb_work_bench`) |
| GPU throughput | 538 M positions/s on an RTX 5090, 343 M on an RTX 4090 (KQRKR) |
| Tablebases | all 145 materials up to 5 pieces, 43 min of RTX 5090 time in total |
| Scale | 33.6 billion positions indexed, 26.2 billion legal |
| Verification | up to 4 pieces: 35/35 tables byte-identical to the CPU solver's. 5 pieces: 1,748/1,748 sample positions from all 110 tables match Lichess (Gaviota) |
| TB-probing in search | node reductions of ~12,000× (KRK d12), ~14,800× (KQK d12), ~18,500× (KQKR d10), ~860× (KPK d12) vs the heuristic |

## Endgame findings

The tables hold the exact result of every legal position. Percentages below are shares
of all legal positions, including ones where a piece can simply be taken, so they
describe the whole material and not a typical game. "Longest win" is the longest forced
mate for the side to move.

### 1. The longest win is a queen ending in disguise

| material | mate in | winner | draws |
|---|---:|---|---:|
| KPP vs KP | 127 | KPP | 14.7% |
| KPP vs KQ | 124 | KPP | 8.0% |
| KQP vs KQ | 124 | KQP | 41.4% |
| KNN vs KP | 115 | KNN | 70.3% |
| KBN vs KN | 107 | KBN | 82.9% |
| KQP vs KP | 105 | KQP | 4.4% |
| KBN vs KP | 104 | KBN | 15.1% |
| KRP vs KQ | 104 | KQ | 9.7% |
| KRP vs KP | 103 | KP | 3.8% |
| KBP vs KN | 100 | KBP | 58.8% |

The longest of all is two pawns against one, mate in 127:
`8/8/8/8/3P2p1/3P4/6k1/4K3 w - - 0 1`. In one line of best play both sides queen
within ten half-moves. The remaining 243 start from queen and pawn against queen.

Two pawns can even beat a queen, in 124 moves: `8/2P5/7q/8/8/4P3/3K4/k7 w - - 0 1`.
White promotes at once and reaches the longest win of queen and pawn against queen.

### 2. An extra pawn beats an extra bishop or knight

Take an equal ending and give one side an extra piece. The pawn, nominally worth a
third of the others, leaves the fewest draws every time, because it can become a queen:

| draws | extra pawn | extra bishop | extra knight |
|---|---:|---:|---:|
| queen vs queen | 41.4% | 53.8% | 56.2% |
| rook vs rook | 43.9% | 77.6% | 79.1% |
| bishop vs bishop | 73.0% | 92.0% | 87.1% |
| knight vs knight | 64.2% | 82.9% | >99.9% |

Without pawns, an extra minor piece usually isn't enough. KRB vs KR and KRN vs KR are
the textbook examples: the stronger side wins only 21.9% and 19.2% of positions.

### 3. Two knights need the enemy to have a pawn

Two knights cannot force mate against a lone king: of 1,608,946 legal positions,
only 92 are decided, all of them mate or mate in 1. Every longer attempt ends in
stalemate or lets the king out.

Give the defender a pawn and that escape can disappear, because the pawn still has a
move. In KNN vs KP the knights then have forced wins of up to 115 moves.

### 4. Queen and minor piece against queen is mostly not a win

| material | extra piece wins | draw | lone queen wins |
|---|---:|---:|---:|
| KQN vs KQ | 26.2% | 56.2% | 17.6% |
| KQB vs KQ | 29.6% | 53.8% | 16.5% |

The extra piece wins less than a third of the time, and the side without it still wins
about one position in six.

### 5. A queen does not simply beat rook and minor piece

| material | queen wins | draw | rook side wins | longest win |
|---|---:|---:|---:|---:|
| KRN vs KQ | 49.5% | 30.9% | 19.6% | mate in 69 |
| KRB vs KQ | 41.7% | 37.0% | 21.3% | mate in 70 |

The queen wins half the time at best, and a bishop holds it off better than a knight
does. When it does win, it can take a very long time.

### 6. More material can mean a longer mate

| material | longest win |
|---|---:|
| KQRB vs K | mate in 5 |
| KQRN vs K | mate in 5 |
| KQBN vs K | mate in 7 |
| KRBN vs K | mate in 29 |

Rook, bishop and knight against a bare king can take 29 moves, while a rook alone never
needs more than 16. In the longest case, `8/8/8/8/8/8/6kB/K5NR w - - 0 1`, the black king
attacks all three pieces and takes the rook. White then has to mate with bishop and
knight, the slowest of the basic mates.

## All 110 five-piece materials

Sorted by share of draws. The longest win of every table was compared with Lichess.

| material | draws | longest win | legal positions |
|---|---:|---:|---:|
| KNN vs KB | >99.9% | mate in 4 | 89,700,629 |
| KNN vs KN | >99.9% | mate in 7 | 92,214,300 |
| KNN vs KR | 96.7% | mate in 41 | 85,829,252 |
| KBB vs KB | 92.0% | mate in 22 | 84,919,862 |
| KBB vs KR | 90.5% | mate in 31 | 81,048,485 |
| KBN vs KB | 87.1% | mate in 39 | 174,949,839 |
| KBN vs KR | 84.2% | mate in 41 | 167,207,085 |
| KBN vs KN | 82.9% | mate in 107 | 179,977,181 |
| KRN vs KR | 79.1% | mate in 41 | 160,061,214 |
| KRB vs KR | 77.6% | mate in 65 | 156,171,346 |
| KNP vs KB | 74.5% | mate in 43 | 542,130,302 |
| KBP vs KB | 73.0% | mate in 51 | 527,533,761 |
| KNN vs KP | 70.3% | mate in 115 | 278,957,312 |
| KBP vs KR | 70.1% | mate in 45 | 504,934,733 |
| KNP vs KR | 69.0% | mate in 67 | 519,531,274 |
| KNP vs KN | 64.2% | mate in 97 | 556,739,460 |
| KPP vs KB | 59.9% | mate in 43 | 208,427,384 |
| KBB vs KN | 59.7% | mate in 78 | 87,433,533 |
| KBP vs KN | 58.8% | mate in 100 | 542,142,919 |
| KQN vs KQ | 56.2% | mate in 41 | 133,981,893 |
| KQB vs KQ | 53.8% | mate in 33 | 130,009,252 |
| KBB vs KP | 52.4% | mate in 83 | 265,058,726 |
| KPP vs KN | 48.7% | mate in 50 | 213,767,752 |
| KRP vs KR | 43.9% | mate in 74 | 483,352,468 |
| KQP vs KQ | 41.4% | mate in 124 | 404,512,069 |
| KRB vs KQ | 37.0% | mate in 70 | 142,499,084 |
| KRR vs KQ | 36.9% | mate in 49 | 67,411,301 |
| KRN vs KQ | 30.9% | mate in 69 | 146,388,952 |
| KBBB vs K | 29.4% | mate in 16 | 28,687,645 |
| KNN vs KQ | 26.6% | mate in 72 | 78,993,121 |
| KNP vs KP | 20.8% | mate in 58 | 428,025,038 |
| KQQ vs KQ | 20.3% | mate in 30 | 57,329,814 |
| KPP vs KR | 19.2% | mate in 54 | 199,951,960 |
| KRR vs KR | 19.1% | mate in 31 | 74,247,432 |
| KRP vs KB | 18.9% | mate in 73 | 505,951,496 |
| KRN vs KB | 18.6% | mate in 31 | 167,803,968 |
| KRB vs KB | 18.1% | mate in 30 | 163,914,100 |
| KBP vs KP | 17.2% | mate in 67 | 417,350,475 |
| KQB vs KR | 16.2% | mate in 40 | 143,681,514 |
| KQN vs KR | 15.7% | mate in 41 | 147,654,155 |
| KBN vs KP | 15.1% | mate in 104 | 544,972,696 |
| KPP vs KP | 14.7% | mate in 127 | 163,262,460 |
| KNNN vs K | 14.7% | mate in 21 | 30,959,067 |
| KRP vs KN | 14.5% | mate in 54 | 520,560,654 |
| KRN vs KN | 14.2% | mate in 37 | 172,831,310 |
| KRB vs KN | 14.1% | mate in 40 | 168,941,442 |
| KRR vs KB | 13.4% | mate in 29 | 78,118,809 |
| KQR vs KQ | 13.1% | mate in 67 | 124,149,900 |
| KQN vs KB | 12.4% | mate in 17 | 155,396,909 |
| KBB vs KQ | 12.0% | mate in 81 | 74,212,354 |
| KQB vs KB | 12.0% | mate in 17 | 151,424,268 |
| KQN vs KN | 10.9% | mate in 21 | 160,424,251 |
| KQR vs KR | 10.7% | mate in 34 | 137,822,162 |
| KQB vs KN | 10.5% | mate in 21 | 156,451,610 |
| KRN vs KP | 10.4% | mate in 68 | 524,096,012 |
| KRB vs KP | 10.3% | mate in 70 | 512,771,332 |
| KRP vs KQ | 9.7% | mate in 104 | 443,515,350 |
| KQP vs KB | 9.7% | mate in 28 | 466,948,215 |
| KQN vs KP | 9.2% | mate in 30 | 487,922,508 |
| KRR vs KN | 9.0% | mate in 40 | 80,632,480 |
| KQB vs KP | 8.9% | mate in 32 | 476,351,742 |
| KPP vs KQ | 8.0% | mate in 124 | 185,236,764 |
| KNP vs KQ | 7.8% | mate in 55 | 479,694,156 |
| KBP vs KQ | 7.7% | mate in 50 | 465,097,615 |
| KQP vs KN | 7.5% | mate in 30 | 481,557,373 |
| KNNP vs K | 7.3% | mate in 28 | 279,741,362 |
| KQR vs KB | 7.3% | mate in 29 | 145,564,916 |
| KQNN vs K | 5.8% | mate in 8 | 81,986,219 |
| KRNN vs K | 5.1% | mate in 15 | 87,613,383 |
| KQR vs KN | 5.0% | mate in 40 | 150,592,258 |
| KBNN vs K | 4.9% | mate in 34 | 90,909,596 |
| KBBP vs K | 4.7% | mate in 30 | 265,864,031 |
| KQP vs KP | 4.4% | mate in 105 | 372,337,147 |
| KBN vs KQ | 4.3% | mate in 53 | 153,534,823 |
| KRP vs KP | 3.8% | mate in 103 | 401,151,952 |
| KQP vs KR | 3.5% | mate in 37 | 444,349,187 |
| KRR vs KP | 3.5% | mate in 50 | 245,195,080 |
| KQBB vs K | 3.4% | mate in 6 | 78,216,633 |
| KQQQ vs K | 3.2% | mate in 3 | 22,098,287 |
| KRBB vs K | 2.7% | mate in 12 | 83,909,691 |
| KBBN vs K | 2.4% | mate in 33 | 88,632,803 |
| KQQR vs K | 2.3% | mate in 4 | 69,499,879 |
| KQQB vs K | 2.0% | mate in 4 | 71,668,435 |
| KQQN vs K | 1.7% | mate in 4 | 73,175,822 |
| KQQP vs K | 1.5% | mate in 4 | 218,057,080 |
| KQRR vs K | 1.4% | mate in 4 | 73,118,401 |
| KQRB vs K | 1.2% | mate in 5 | 152,000,134 |
| KQRN vs K | 1.0% | mate in 5 | 155,000,267 |
| KQR vs KP | 0.9% | mate in 43 | 459,223,478 |
| KBPP vs K | 0.8% | mate in 25 | 209,039,191 |
| KQBP vs K | 0.8% | mate in 9 | 479,620,804 |
| KQBN vs K | 0.7% | mate in 7 | 160,420,548 |
| KQRP vs K | 0.7% | mate in 7 | 463,278,689 |
| KQNP vs K | 0.6% | mate in 9 | 491,150,124 |
| KRRR vs K | 0.6% | mate in 5 | 25,729,928 |
| KNPP vs K | 0.6% | mate in 32 | 214,370,923 |
| KRRB vs K | 0.5% | mate in 10 | 80,883,557 |
| KBNP vs K | 0.5% | mate in 33 | 546,535,330 |
| KQQ vs KP | 0.5% | mate in 22 | 215,737,162 |
| KQPP vs K | 0.4% | mate in 9 | 187,202,935 |
| KRRN vs K | 0.4% | mate in 10 | 82,349,727 |
| KRBP vs K | 0.4% | mate in 16 | 515,263,621 |
| KPPP vs K | 0.4% | mate in 33 | 54,450,420 |
| KRNP vs K | 0.3% | mate in 17 | 526,582,214 |
| KRBN vs K | 0.3% | mate in 29 | 171,777,043 |
| KRRP vs K | 0.2% | mate in 14 | 246,901,841 |
| KRPP vs K | 0.1% | mate in 15 | 201,306,324 |
| KQQ vs KR | 0.1% | mate in 35 | 64,165,945 |
| KQQ vs KN | 0.1% | mate in 19 | 70,550,993 |
| KQQ vs KB | <0.1% | mate in 15 | 68,037,322 |

## The 35 smaller materials

| material | draws | longest win | legal positions |
|---|---:|---:|---:|
| KB vs K | 100% | none | 53,380 |
| KN vs K | 100% | none | 54,926 |
| KB vs KN | >99.9% | mate in 1 | 3,117,438 |
| KN vs KN | >99.9% | mate in 1 | 3,206,404 |
| KB vs KB | >99.9% | mate in 1 | 3,028,472 |
| KNN vs K | >99.9% | mate in 1 | 1,608,946 |
| KB vs KP | 85.1% | mate in 29 | 9,427,184 |
| KR vs KB | 81.5% | mate in 29 | 2,892,872 |
| KN vs KP | 77.0% | mate in 29 | 9,685,770 |
| KR vs KN | 71.7% | mate in 40 | 2,981,838 |
| KR vs KR | 70.2% | mate in 19 | 2,757,272 |
| KQ vs KQ | 57.8% | mate in 13 | 2,291,176 |
| KBB vs K | 55.4% | mate in 19 | 1,524,434 |
| KP vs KP | 33.4% | mate in 33 | 7,436,088 |
| KP vs K | 32.8% | mate in 28 | 165,676 |
| KR vs KP | 13.4% | mate in 43 | 9,031,524 |
| KQ vs KB | 13.3% | mate in 17 | 2,659,824 |
| KQ vs KN | 11.7% | mate in 21 | 2,748,790 |
| KNP vs K | 11.5% | mate in 27 | 9,699,457 |
| KBP vs K | 11.0% | mate in 31 | 9,441,347 |
| KBN vs K | 10.3% | mate in 33 | 3,138,965 |
| KQ vs KP | 7.5% | mate in 29 | 8,352,472 |
| KQ vs K | 6.3% | mate in 10 | 47,136 |
| KQN vs K | 6.0% | mate in 9 | 2,802,307 |
| KQB vs K | 6.0% | mate in 8 | 2,733,056 |
| KR vs K | 5.6% | mate in 16 | 51,044 |
| KRN vs K | 5.3% | mate in 16 | 3,013,828 |
| KRB vs K | 5.2% | mate in 16 | 2,945,708 |
| KPP vs K | 4.9% | mate in 32 | 3,719,043 |
| KQ vs KR | 3.5% | mate in 35 | 2,524,224 |
| KQP vs K | 1.7% | mate in 10 | 8,398,429 |
| KQQ vs K | 1.5% | mate in 4 | 1,235,796 |
| KRP vs K | 1.4% | mate in 16 | 9,063,318 |
| KQR vs K | 0.7% | mate in 6 | 2,631,408 |
| KRR vs K | 0.2% | mate in 7 | 1,405,810 |
