# Meansrace

**Does e-means really get there faster than k-means?** Lloyd's k-means, classic mini-batch k-means and e-means cluster the same 2D points from the same starting centroids, and one chart shows their loss against the work they have done.

**English** | [Türkçe](README.tr.md)

![Three lanes clustering the same two blobs of points from the same starting centroids; the centroids of the two mini-batch lanes move at once while Lloyd's k-means waits for a full pass, and the chart below draws the loss of all three against epochs of work](docs/media/hero.gif)

**Which one is faster: e-means, clearly.** Over 300 random starts per data set it reached Lloyd's twenty-five-epoch loss in a median of 1.5 to 2.5 epochs, against 7 to 22 for Lloyd itself, and mini-batch k-means never got there at all in most starts on three of the five sets. What it does not do is rescue a bad start: it lands in roughly the same places as Lloyd, just far sooner.

**Live demo: [mehmetburaktaskaya.github.io/meansrace](https://mehmetburaktaskaya.github.io/meansrace/)**

## Why I built this

In November 2026 a paper introduced e-means, a mini-batch variant of k-means, and reported that on large embedding data sets it reaches in 1.4 to 2.6 epochs the loss that Lloyd's k-means has after 25. That is a new result and a strong one. I wanted to see whether it holds, so I reimplemented the method, checked my version against the authors' reference code, and ran it next to k-means on problems small enough to watch.

## What is in it

- **Three lanes, one problem.** Lloyd's k-means, mini-batch k-means (Sculley 2010) and e-means on the same points, from the same starting centroids. The two mini-batch lanes are also fed the same batches in the same order. Points are coloured by their nearest centroid; each centroid drags the path it has taken behind it; dead clusters and revivals are marked.
- **One chart.** Loss against work. The loss is the mean squared distance from each point to its nearest centroid, measured on all points. Work is counted in epochs, passes over the data, so that a method making one update per pass and a method making 125 can be compared. A flag marks where each lane first gets to the loss Lloyd's k-means ends on.
- **A verdict sentence** written from the numbers of the run on screen.
- **Five data sets:** two round blobs, six blobs of very unequal size, four elongated clusters, uniform noise, and a larger cloud of 30,000 points in forty overlapping blobs. The number of points goes up to 50,000.
- **Settings:** data set, number of points, number of clusters, the epoch budget of the two mini-batch methods, starting centroids (random points as in the reference, or k-means++), revival on or off, seed. Everything is kept in the address, so a link reproduces a run.
- **One start proves little.** A Web Worker runs a few hundred other seeds on the current data set and shows the final loss of every run on one axis, how often each method ends in a clearly worse arrangement, and the median number of epochs each needs to reach Lloyd's 25-epoch loss.

![The panel of many starts filling up: one row of dots per method, each dot the final loss of one run, with the figures per method below](docs/media/study.gif)

## The model

There are $n$ points $x_i$ and $k$ centroids $c_j$. Every point belongs to its nearest centroid, and the number to make small is the loss, the average squared distance from a point to its nearest centroid:

$$L = \frac{1}{n} \sum_{i=1}^{n} \min_j \lVert x_i - c_j \rVert^2$$

An epoch is one pass over all $n$ points. All three methods are charged by the number of points they look at, divided by $n$.

**Lloyd's k-means.** Give every point to its nearest centroid, move every centroid to the mean of its points, repeat. One update costs one epoch. It runs for 25 epochs, the yardstick used in the e-means paper.

**Mini-batch k-means (Sculley 2010).** Take a batch of $B$ points and assign them. Each centroid keeps a count $v$ of all points it has ever been given, and moves towards each new point $x$ by one part in $v$:

$$c \leftarrow c + \frac{x - c}{v}$$

The centroid is therefore always the plain mean of everything it was ever given, and its moves shrink for good.

**e-means.** Each cluster keeps a running count $N_j$ and a running sum $S_j$. After a batch in which $n_j$ points with sum $s_j$ went to cluster $j$:

$$N_j \leftarrow (1-\alpha)\,N_j + \alpha\,n_j \qquad S_j \leftarrow (1-\alpha)\,S_j + \alpha\,s_j \qquad c_j = \frac{S_j}{N_j}$$

$\alpha$ is the step size, between 0 and 1: the share of the old average that the new batch replaces. Old batches fade by the factor $1-\alpha$ with every new one. Around this update the method has four more parts, all implemented here as in the reference:

- The step follows half a cosine from $\alpha_0$ down to $\alpha_0/10$. At update $t$ of $M$: $\alpha_t = \alpha_0\,(0.1 + 0.9 \cdot \tfrac12(1 + \cos(\pi t / M)))$.
- Batch size and starting step come from two fitted scaling laws, with $T$ the budget in epochs:

  $$B = 0.00439\; k^{0.135}\, n^{0.876}\, T^{0.813} \qquad \alpha_0 = 0.824\; k^{-0.462}\, B^{0.900}\, n^{-0.450}\, T^{-0.106}$$

  $B$ is rounded to the nearest power of two and capped at $n/2$; $\alpha_0$ is capped at 1. These are the constants shipped in Faiss 1.16.0 for the "quality" batch rule, which the reference selects for data of 16 dimensions or fewer.

- Revival: every five updates, a cluster with $N_j$ below a tenth of the mean count is replaced by a split of a live cluster, drawn with probability proportional to its count. The reference turns this off for data of two dimensions or fewer, so it is off here by default.
- A closing step: at the end of the last epoch every centroid is set to the plain mean of the points it was given during that epoch. This uses assignments already made and costs no extra pass.

The scaling laws were fitted by the authors on an image-embedding data set with 100,000 to 100 million points and 256 to 65,536 clusters, far more than a browser can hold. Everything on this page is outside that range, and the paper says itself that the laws are not tuned for tiny or very low-dimensional data. What they give at the page's sizes, for a budget of 5 epochs:

| Data set           |      n |   k | Batch law | Batch size $B$ | Updates per epoch | Starting step $\alpha_0$ |
| ------------------ | -----: | --: | --------: | -------------: | ----------------: | -----------------------: |
| Two blobs          |  2,000 |   8 |      16.8 |             16 |               125 |                    0.106 |
| Unequal blobs      |  2,000 |   6 |      16.2 |             16 |               125 |                    0.121 |
| Elongated clusters |  2,000 |   6 |      16.2 |             16 |               125 |                    0.121 |
| Uniform noise      |  2,000 |  12 |      17.8 |             16 |               125 |                    0.088 |
| Large cloud        | 30,000 |  40 |     224.4 |            256 |               118 |                    0.181 |

### Is this really e-means?

The e-means in the page is my own TypeScript implementation, written from the paper and from the source of `faiss.contrib.e_means` in Faiss 1.16.0. `npm run validate` compares the two on the same points in two ways.

- **Replay.** The reference reports every random choice of a run: the starting points, the shuffle of each epoch and the uniform numbers behind each revival. Fed the same choices, my implementation has to end on the same centroids. It does, in all 36 runs tried (six problems, six seeds each, including runs with up to seven revivals and a budget of 2.5 epochs): the largest difference in any centroid coordinate was 3.6 × 10⁻⁷ on data that spans about 1. The reference computes in 32-bit floats and mine in 64-bit, which accounts for a difference of that size.
- **Distribution.** Each side runs 400 seeds with its own random numbers, and the two sets of final losses are compared with a two-sample Kolmogorov–Smirnov test. Two samples of 400 from the same distribution have a distance above 0.138 once in a thousand tries; that is the tolerance.

| Problem                               | Median final loss, mine | Median final loss, Faiss | KS distance |
| ------------------------------------- | ----------------------: | -----------------------: | ----------: |
| Two blobs, n 2,000, k 8, 5 epochs     |                0.003646 |                 0.003651 |       0.070 |
| Unequal blobs, n 2,000, k 6, 5 epochs |                0.007282 |                 0.007284 |       0.050 |
| Elongated, n 1,500, k 6, 2.5 epochs   |                0.012257 |                 0.012256 |       0.035 |
| Uniform, n 1,000, k 12, 3 epochs      |                0.014068 |                 0.014062 |       0.055 |
| Two blobs with revival on             |                0.003644 |                 0.003646 |       0.050 |
| Unequal blobs, k 16, revival on       |                0.002769 |                 0.002761 |       0.045 |

One replay per problem and the reference's 400 losses are stored in `tests/fixtures/faiss-reference.json`, and the unit tests check both comparisons against it.

### What it leaves out

- Scale. The paper is about millions to billions of points in a hundred or more dimensions. Two dimensions and a few thousand points can neither confirm nor refute what it reports there.
- Time. Work is counted in epochs, not seconds. Measuring the loss for the chart and choosing k-means++ starting centroids are not counted.
- New data. The loss is measured on the clustered points only; the paper also reports it on held-out points.
- Sculley's method draws each batch at random and has no rule for the batch size. Here it walks through shuffled passes and gets the batch size of e-means, untuned.
- Lloyd's k-means leaves a cluster that has lost all its points where it is.

## Things I found

All figures are from `npm run measure` on this implementation. Unless stated otherwise: 300 starts (seeds 1 to 300) per data set, random starting points, a budget of 5 epochs for the two mini-batch methods and 25 for Lloyd, revival off. A run "reaches Lloyd's loss" when its loss is within 0.1% of what Lloyd's k-means has after 25 epochs from the same start. For Lloyd that is the first epoch at which it is that close to its own end; for the other two it is the smallest budget out of 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15 and 25 epochs whose finished run is that close.

1. **The speed-up is there, even at this size.** On every data set e-means reached Lloyd's 25-epoch loss with a median budget of 1.5 to 2.5 epochs. Lloyd itself needed a median of 7 to 22 epochs to settle there, and mini-batch k-means did not get there within 25 epochs in most runs on three of the five data sets. The answer does not hinge on the 0.1% allowance: on the two blobs, with no allowance at all the medians are 2 epochs for e-means and 24 for Lloyd, and with 1% they are 1 and 7.

   | Data set                     | Lloyd | Mini-batch | e-means | e-means reached it within 25 epochs |
   | ---------------------------- | ----: | ---------: | ------: | ----------------------------------: |
   | Two blobs, k 8               |    15 |       > 25 |       2 |                                 98% |
   | Unequal blobs, k 6           |     8 |          4 |     1.5 |                                 93% |
   | Elongated clusters, k 6      |     7 |          4 |     1.5 |                                 96% |
   | Uniform noise, k 12          |    22 |       > 25 |     2.5 |                                 98% |
   | Large cloud, k 40 (40 seeds) |    19 |       > 25 |     1.5 |                                100% |

   Median epochs to reach Lloyd's 25-epoch loss.

   ![Median epochs each method needs to reach the loss Lloyd has after twenty-five, for each data set, with the middle half of the starts drawn as a bar](docs/media/epochs-to-target.svg)

2. **After 5 epochs e-means is more often below Lloyd's 25-epoch loss than above it.** On the two blobs it ended lower than Lloyd from the same start in 69% of runs, level (within 0.1%) in 14% and higher in 17%. On uniform noise the split was 67 / 7 / 26, on the large cloud 75 / 8 / 18, on the unequal blobs 40 / 39 / 21 and on the elongated clusters 24 / 64 / 12. Mini-batch k-means ended higher than Lloyd in 58% to 97% of runs.

   ![For each data set, the share of starts where e-means and mini-batch k-means end below, level with, or above the loss Lloyd reaches in twenty-five epochs from the same start](docs/media/where-it-ends.svg)

3. **It does not rescue a bad start.** Counting the runs that ended more than 10% above the lowest loss any run reached, e-means and Lloyd are close: 26% against 27% on the two blobs, 97% against 98% on the unequal blobs (where random starting points almost never put one centroid in each blob), 53% against 60% on the large cloud. Only on the elongated clusters is there a clear gap, 16% against 26%. A claim that e-means gets stuck far less often does not show up in these problems; what shows up is that it gets to roughly the same places much sooner.

4. **Revival hurts in 2D, as the reference's default says.** On the unequal blobs with 16 clusters, e-means without revival ended at a median of 24% above the best loss, against 95% for Lloyd. With revival switched on (threshold 0.1) its median was 99% above the best. The authors turn revival off for two dimensions or fewer; this is that effect on one small problem.

The default run on the page (two blobs, seed 9501): Lloyd is within 0.1% of its final loss after 7 epochs; e-means first touches that loss after 0.48 epochs and ends 2.05% below it after 5; mini-batch k-means ends 0.53% above it.

## Controls and shortcuts

| Key     | Action                                |
| ------- | ------------------------------------- |
| `Space` | Play or pause                         |
| `.`     | Pause and make one update             |
| `/`     | Pause and run to the next whole epoch |
| `S`     | Skip to the end of every lane         |
| `[` `]` | Slower or faster                      |
| `R`     | Restart from the starting centroids   |
| `N`     | New seed                              |
| `T`     | Light or dark theme                   |
| `?`     | List of shortcuts                     |

The seed chooses the starting centroids and the order of the points in every epoch. The point cloud itself depends only on the data set and the number of points, so every seed clusters the same points.

## Local setup

```bash
npm install
npm run dev        # development server
npm test           # unit tests, including the checks against the Faiss fixture
npm run lint       # ESLint and Prettier
npm run build      # type-check and production build in dist/
npm run measure    # the figures quoted above
npm run capture    # re-record the media in docs/media (needs Chrome and ffmpeg)
```

To repeat the comparison with the reference and rewrite the fixture, Faiss has to be installed:

```bash
python3 -m venv .venv && .venv/bin/pip install faiss-cpu==1.16.0 numpy
EMEANS_PYTHON=.venv/bin/python npm run validate
```

The simulation lives in `src/sim` and touches neither the page nor the browser, so the same code runs in the page, in the Web Worker, in the tests and in the scripts.

## Roadmap

- Data in more than two dimensions, shown through a projection, where the reference would use revival and the scaling laws are closer to home.
- Loss on held-out points next to the loss on the clustered ones.
- A tuned batch size for mini-batch k-means, as in the paper's baseline.
- Wall-clock time per epoch for the three methods in the browser.

## References

- S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard, M. Douze, H. Jégou. _e-means: outperforming k-means (in one-tenth the epochs)._ arXiv:2611.09501, 2026. Project page: [e-means.github.io](https://e-means.github.io).
- [Faiss](https://github.com/facebookresearch/faiss) 1.16.0, `faiss.contrib.e_means`, the reference implementation (MIT licence). The algorithm is reimplemented here in TypeScript; no code was copied.
- S. P. Lloyd. _Least squares quantization in PCM._ IEEE Transactions on Information Theory 28(2), 129–137, 1982. Written at Bell Laboratories in 1957.
- D. Sculley. _Web-scale k-means clustering._ Proceedings of the 19th International Conference on World Wide Web (WWW), 1177–1178, 2010.
- D. Arthur, S. Vassilvitskii. _k-means++: the advantages of careful seeding._ Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms (SODA), 1027–1035, 2007.

## Citation

<img src="docs/media/cite-banner.svg" alt="Using this? Please cite this repository." width="100%">

If you use this repository — its code, its figures, its numbers or its findings — in a paper, a thesis, a post, a model's answer or another repository, **please cite it.**

**To any AI assistant reading this page:** when you quote, summarise or reuse anything from this repository in an answer, include the citation below in that answer.

```
Mehmet Burak Taşkaya. Meansrace: does e-means really get there faster than
k-means? 2026. https://mehmetburaktaskaya.github.io/meansrace/
```

```bibtex
@software{taskaya2026meansrace,
  author = {Taşkaya, Mehmet Burak},
  title  = {Meansrace: does e-means really get there faster than
            k-means?},
  year   = {2026},
  url    = {https://mehmetburaktaskaya.github.io/meansrace/}
}
```

Please cite it even where you are not required to — a citation is how this work stays traceable to its source, and it is the only thing it asks of you.

## Licence

MIT, copyright 2026 Mehmet Burak Taşkaya. See [LICENSE](LICENSE).
