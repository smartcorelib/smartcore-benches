window.BENCHMARK_DATA = {
  "lastUpdate": 1798818306615,
  "repoUrl": "https://github.com/smartcorelib/smartcore-benches",
  "entries": {
    "Benchmark": [
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "67929d1521b5937433d6d280bb8aeafe94a56a74",
          "message": "fix(iai): read total.summary.Ir.metrics, not the per-segment events\n\nThe previous adapter looked at callgrind_run.events.Ir.metrics, but the\nactual summary.v3 schema puts aggregated values under\ncallgrind_run.total.summary.Ir.metrics (with segments[].events as a\nper-segment breakdown). The adapter found 0 entries against the real\nCI NDJSON (12 bench lines parsed, 0 extracted) and the workflow failed\nwith 'no iai benchmark entries extracted'.\n\nLocate the Ir metric via total.summary first (the headline number the\nterminal shows), falling back to segments[0].events if total is absent.\nValidated against the real CI artifact from run 31323708625 — all 12\nbench entries extract cleanly. Update AGENTS.md schema note to the real\npath.",
          "timestamp": "2026-08-09T17:33:54+01:00",
          "tree_id": "90722cc06f6e3fb804a389a41e6ec9e076f2c5ab",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/67929d1521b5937433d6d280bb8aeafe94a56a74"
        },
        "date": 1786293440937,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "25d362a133f9b8ddec6d16ed4c4f3b6d0f38fc47",
          "message": "docs(readme): add emojis to live chart links",
          "timestamp": "2026-08-09T17:41:58+01:00",
          "tree_id": "9c2f820576befd738e5f5c13362b815d27e0ada3",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/25d362a133f9b8ddec6d16ed4c4f3b6d0f38fc47"
        },
        "date": 1786293862291,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "25d362a133f9b8ddec6d16ed4c4f3b6d0f38fc47",
          "message": "docs(readme): add emojis to live chart links",
          "timestamp": "2026-08-09T16:41:58Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/25d362a133f9b8ddec6d16ed4c4f3b6d0f38fc47"
        },
        "date": 1786351655998,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "25d362a133f9b8ddec6d16ed4c4f3b6d0f38fc47",
          "message": "docs(readme): add emojis to live chart links",
          "timestamp": "2026-08-09T16:41:58Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/25d362a133f9b8ddec6d16ed4c4f3b6d0f38fc47"
        },
        "date": 1786380331499,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786436100933,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786523229381,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786609764447,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786695867370,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786779561109,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786865981668,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1786953550203,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1787039256568,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1787125725668,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1787212238773,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20329144,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76066223,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "2d892ff94ae10f50b7a328ea9b1d033b0241b26a",
          "message": "bench(criterion): record v0.6.5 results [skip ci]",
          "timestamp": "2026-08-10T17:01:14Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/2d892ff94ae10f50b7a328ea9b1d033b0241b26a"
        },
        "date": 1787298725789,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "7ddb398df7f6299e4fc1155be68642f6de355f90",
          "message": "add harness and agents doc",
          "timestamp": "2026-08-21T13:49:12+01:00",
          "tree_id": "c352bdac10823ac3895315b1a0b47ccd06915a33",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/7ddb398df7f6299e4fc1155be68642f6de355f90"
        },
        "date": 1787316715896,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "7ddb398df7f6299e4fc1155be68642f6de355f90",
          "message": "add harness and agents doc",
          "timestamp": "2026-08-21T12:49:12Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/7ddb398df7f6299e4fc1155be68642f6de355f90"
        },
        "date": 1787316878414,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "4a2622b8337bd4807aaebd9504148a48bd89d06b",
          "message": "fix(criterion): run only criterion benches so the full suite is recorded\n\nA bare `cargo bench -- --output-format bencher` also executes the iai_*\nbinaries, whose Linux main execs iai-callgrind-runner (not installed in\nthe criterion job). cargo aborts at iai_ab, so every bench sorted after\nit (iterator_mut, linear, matmul, naive_bayes, svc, svd) never ran and\nthe stored snapshots were partial. Pass the 10 criterion benches\nexplicitly and set pipefail so a bench failure fails the step.\n\nDrop the partial v0.6.7 snapshot so the next run re-records it.",
          "timestamp": "2026-08-21T14:14:41+01:00",
          "tree_id": "085a249a767d48a27be97fe7df0b2095fa5fedf0",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a2622b8337bd4807aaebd9504148a48bd89d06b"
        },
        "date": 1787318230259,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "543598f895910d6dc6bac938486defd3e60cff31",
          "message": "fix(linear): use a valid grid so LinearRegression::fit does not panic\n\nThe legacy grid (n_samples 10-100, n_features up to 1000) predates the\nintercept-augmentation rework: fit now solves an n x (p+1) system, so\nany case with p + 1 > n_samples is underdetermined. The SVD solver then\nindexes past b in SVD::solve (index out of bounds) and QR panics with\n'Matrix is rank deficient'. Both should be Err(Failed); filed upstream\nas smartcorelib/smartcore#435.\n\nReplace the grid with n_samples > n_features + 1 pairs\n(64x16, 256x64, 1024x256) and keep the default SVD solver. The bench\nnever recorded data in CI before (blocked by the iai_ab abort), so no\nhistory continuity is lost.",
          "timestamp": "2026-08-21T15:19:34+01:00",
          "tree_id": "5cb9e4b6b667c611193392fbf582708ef6474b36",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/543598f895910d6dc6bac938486defd3e60cff31"
        },
        "date": 1787322130454,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "41c23ae4e7f6bed4b25042da0a93242e72df99c6",
          "message": "build: criterion 0.8.2, MSRV 1.86, bounded bench runtime; bench smartcore 0.6.10\n\n- criterion 0.5 -> 0.8.2 (0.8 needs Rust 1.86; rust-version raised\n  accordingly - CI runs stable, smartcore itself stays MSRV 1.85).\n  Replace deprecated criterion::black_box with std::hint::black_box.\n- Cap wall-clock cost via CLI (criterion 0.8 removed Criterion.toml):\n  --warm-up-time 0.5 --measurement-time 2 --sample-size 20 keeps the\n  full suite inside ~15 min on shared runners instead of hours.\n- Trim MultiClassSVC::fit grid to 100/500/1000 x 10/100: RBF SVM fit\n  scales ~quadratically; CI measured 7.5 s/fit at 1000x100 and the old\n  10000-sample rows needed minutes per fit (run cancelled after >1 h\n  stuck in svc).\n- Lockfile now resolves smartcore 0.6.10 for the next recording run.",
          "timestamp": "2026-08-21T16:55:03+01:00",
          "tree_id": "89819297b0ca36d44621d48fc88842e78986f2ff",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/41c23ae4e7f6bed4b25042da0a93242e72df99c6"
        },
        "date": 1787327868623,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "a0b2669a95ea9bc02f12c58c06019c5adbb59652",
          "message": "bench(criterion): record v0.6.10 results [skip ci]",
          "timestamp": "2026-08-21T16:20:36Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/a0b2669a95ea9bc02f12c58c06019c5adbb59652"
        },
        "date": 1787384399784,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "a0b2669a95ea9bc02f12c58c06019c5adbb59652",
          "message": "bench(criterion): record v0.6.10 results [skip ci]",
          "timestamp": "2026-08-21T16:20:36Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/a0b2669a95ea9bc02f12c58c06019c5adbb59652"
        },
        "date": 1787470890026,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "a0b2669a95ea9bc02f12c58c06019c5adbb59652",
          "message": "bench(criterion): record v0.6.10 results [skip ci]",
          "timestamp": "2026-08-21T16:20:36Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/a0b2669a95ea9bc02f12c58c06019c5adbb59652"
        },
        "date": 1787558598359,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "c9e5a99a1813d61ff3026797cc708737a2d97ea8",
          "message": "bench(criterion): record v0.6.11 results [skip ci]",
          "timestamp": "2026-08-24T08:26:26Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/c9e5a99a1813d61ff3026797cc708737a2d97ea8"
        },
        "date": 1787591749032,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "d28e8cea28566ca0127bf981e8d3fd75b9130478",
          "message": "bench(criterion): record v0.6.12 results [skip ci]",
          "timestamp": "2026-08-24T17:38:48Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/d28e8cea28566ca0127bf981e8d3fd75b9130478"
        },
        "date": 1787644372619,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "d28e8cea28566ca0127bf981e8d3fd75b9130478",
          "message": "bench(criterion): record v0.6.12 results [skip ci]",
          "timestamp": "2026-08-24T17:38:48Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/d28e8cea28566ca0127bf981e8d3fd75b9130478"
        },
        "date": 1787653824299,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "1b2eb0fde4141dcade56ace88e9726713cf0de22",
          "message": "bench(criterion): record v0.6.13 results [skip ci]",
          "timestamp": "2026-08-25T10:54:07Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1b2eb0fde4141dcade56ace88e9726713cf0de22"
        },
        "date": 1787730864936,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "1b2eb0fde4141dcade56ace88e9726713cf0de22",
          "message": "bench(criterion): record v0.6.13 results [skip ci]",
          "timestamp": "2026-08-25T10:54:07Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1b2eb0fde4141dcade56ace88e9726713cf0de22"
        },
        "date": 1787746585479,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1787854504686,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1787945098585,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788008968626,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788094045767,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788188580111,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788265990717,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788350784923,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788437093905,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788523666663,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788606947496,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788694790163,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788787805966,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788869272283,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1788956360778,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789042409686,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789128678519,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789212973193,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789303356273,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789394025880,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789475952375,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789562108906,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789648514225,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789733605889,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789818957312,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789906497997,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1789998957799,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790080483936,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790167494139,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790253769956,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790340269425,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790424741583,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790513830954,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "147686f018600f3be5f4f6c46b824e183fd6a89d",
          "message": "bench(criterion): record v0.6.14 results [skip ci]",
          "timestamp": "2026-08-26T12:39:31Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/147686f018600f3be5f4f6c46b824e183fd6a89d"
        },
        "date": 1790608689965,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "19896bc921154b186cb3f553d970f6926f7817b8",
          "message": "bench(criterion): record v0.6.15 results [skip ci]",
          "timestamp": "2026-09-28T15:38:54Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/19896bc921154b186cb3f553d970f6926f7817b8"
        },
        "date": 1790690310415,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "19896bc921154b186cb3f553d970f6926f7817b8",
          "message": "bench(criterion): record v0.6.15 results [skip ci]",
          "timestamp": "2026-09-28T15:38:54Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/19896bc921154b186cb3f553d970f6926f7817b8"
        },
        "date": 1790775395861,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15886971,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807278865,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369313,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198507,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421292,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20270901,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66929673,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76126330,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 599936426,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 860315552,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 599936825,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "19896bc921154b186cb3f553d970f6926f7817b8",
          "message": "bench(criterion): record v0.6.15 results [skip ci]",
          "timestamp": "2026-09-28T15:38:54Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/19896bc921154b186cb3f553d970f6926f7817b8"
        },
        "date": 1790864717241,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "19896bc921154b186cb3f553d970f6926f7817b8",
          "message": "bench(criterion): record v0.6.15 results [skip ci]",
          "timestamp": "2026-09-28T15:38:54Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/19896bc921154b186cb3f553d970f6926f7817b8"
        },
        "date": 1790948894266,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "19896bc921154b186cb3f553d970f6926f7817b8",
          "message": "bench(criterion): record v0.6.15 results [skip ci]",
          "timestamp": "2026-09-28T15:38:54Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/19896bc921154b186cb3f553d970f6926f7817b8"
        },
        "date": 1791030444238,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "19896bc921154b186cb3f553d970f6926f7817b8",
          "message": "bench(criterion): record v0.6.15 results [skip ci]",
          "timestamp": "2026-09-28T15:38:54Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/19896bc921154b186cb3f553d970f6926f7817b8"
        },
        "date": 1791119394737,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "tunedconsulting@gmail.com",
            "name": "Lorenzo",
            "username": "Mec-iS"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T23:02:34+09:00",
          "tree_id": "c405b0b2f81e2636bb987f42e0ab8ec27e4d762e",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791122717996,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791215547850,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791295731291,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791383119749,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791469976028,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791555538868,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791639177741,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791727008378,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 23035721,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "16fbadbdba5fa7e5052596b62c65cd395fb6d109",
          "message": "Merge pull request #7 from slievens/rf-bench\n\nbench: add RandomForestRegressor benches",
          "timestamp": "2026-10-04T14:02:34Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/16fbadbdba5fa7e5052596b62c65cd395fb6d109"
        },
        "date": 1791823305306,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "729a2160070852f4424b2e2150dd9f356863ee9d",
          "message": "bench(criterion): record v0.6.16 results [skip ci]",
          "timestamp": "2026-10-12T17:05:57Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/729a2160070852f4424b2e2150dd9f356863ee9d"
        },
        "date": 1791903496622,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "13087841+jolars@users.noreply.github.com",
            "name": "Johan Larsson",
            "username": "jolars"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T06:12:10+01:00",
          "tree_id": "0199418b290e779c30eccaf7020c2e5883d0d37a",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1791954861880,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1791982260584,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792067843850,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792153044477,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792236842088,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792325020431,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792420509974,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792500118277,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792587237795,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792673830058,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Johan Larsson",
            "username": "jolars",
            "email": "13087841+jolars@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266",
          "message": "feat: add lasso and elastic net benchmarks (#9)",
          "timestamp": "2026-10-14T05:12:10Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/4a1e77c6cd1f0e4a4163847ddb0dfe999b98c266"
        },
        "date": 1792758926096,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "committer": {
            "email": "41898282+github-actions[bot]@users.noreply.github.com",
            "name": "github-actions[bot]",
            "username": "github-actions[bot]"
          },
          "distinct": true,
          "id": "fc11e0662ba1f886ce2e13c4ff15b9e7478df30b",
          "message": "ci: bench smartcore refs via workflow_dispatch input; tighten iai gate to 4%\n\n- bench.yml accepts an optional smartcore_ref input (a smartcore branch\n  or SHA). When set, both jobs check out smartcore at that ref into\n  smartcore/ and repoint the dep with a [patch.crates-io] override\n  (mirroring smartcore's release-bench.yml). Ref runs skip the\n  per-version benches-results storage and post their status checks\n  back to the benched SHA; the concurrency group keys ref runs by ref.\n- fix the iai status check: context.job is the job name, never\n  \"success\", so the posted state was always failure. The real\n  conclusion now comes from ${{ job.status }}.\n- iai alert threshold 120% -> 104% (fails on a >4% Ir regression);\n  status description and docs updated to match.\n- docs: README + AGENTS cover the new input and threshold; .gitignore\n  covers a local /.cargo/ patch override.",
          "timestamp": "2026-10-23T19:24:36+01:00",
          "tree_id": "06037ed1265c4a537f6d620621a123a314e7dc70",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/fc11e0662ba1f886ce2e13c4ff15b9e7478df30b"
        },
        "date": 1792780084180,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "fc11e0662ba1f886ce2e13c4ff15b9e7478df30b",
          "message": "ci: bench smartcore refs via workflow_dispatch input; tighten iai gate to 4%\n\n- bench.yml accepts an optional smartcore_ref input (a smartcore branch\n  or SHA). When set, both jobs check out smartcore at that ref into\n  smartcore/ and repoint the dep with a [patch.crates-io] override\n  (mirroring smartcore's release-bench.yml). Ref runs skip the\n  per-version benches-results storage and post their status checks\n  back to the benched SHA; the concurrency group keys ref runs by ref.\n- fix the iai status check: context.job is the job name, never\n  \"success\", so the posted state was always failure. The real\n  conclusion now comes from ${{ job.status }}.\n- iai alert threshold 120% -> 104% (fails on a >4% Ir regression);\n  status description and docs updated to match.\n- docs: README + AGENTS cover the new input and threshold; .gitignore\n  covers a local /.cargo/ patch override.",
          "timestamp": "2026-10-23T18:21:40Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/fc11e0662ba1f886ce2e13c4ff15b9e7478df30b"
        },
        "date": 1792782484799,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10259134,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "committer": {
            "name": "github-actions[bot]",
            "username": "github-actions[bot]",
            "email": "41898282+github-actions[bot]@users.noreply.github.com"
          },
          "id": "fc11e0662ba1f886ce2e13c4ff15b9e7478df30b",
          "message": "ci: bench smartcore refs via workflow_dispatch input; tighten iai gate to 4%\n\n- bench.yml accepts an optional smartcore_ref input (a smartcore branch\n  or SHA). When set, both jobs check out smartcore at that ref into\n  smartcore/ and repoint the dep with a [patch.crates-io] override\n  (mirroring smartcore's release-bench.yml). Ref runs skip the\n  per-version benches-results storage and post their status checks\n  back to the benched SHA; the concurrency group keys ref runs by ref.\n- fix the iai status check: context.job is the job name, never\n  \"success\", so the posted state was always failure. The real\n  conclusion now comes from ${{ job.status }}.\n- iai alert threshold 120% -> 104% (fails on a >4% Ir regression);\n  status description and docs updated to match.\n- docs: README + AGENTS cover the new input and threshold; .gitignore\n  covers a local /.cargo/ patch override.",
          "timestamp": "2026-10-23T18:21:40Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/fc11e0662ba1f886ce2e13c4ff15b9e7478df30b"
        },
        "date": 1792819737916,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "tunedconsulting@gmail.com",
            "name": "Lorenzo",
            "username": "Mec-iS"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8e5577dce20168ab78881c0af1c51d3bbc84778e",
          "message": "fix(ci): make smartcore_ref runs bench the ref, not the crates.io release (#12)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T15:08:46+09:00",
          "tree_id": "28bb5ccb8bbcf5c5ebde1e3d18a0ab341a601c5f",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/8e5577dce20168ab78881c0af1c51d3bbc84778e"
        },
        "date": 1792822247761,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "5492873+slievens@users.noreply.github.com",
            "name": "slievens",
            "username": "slievens"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7dd90300b9777a2354e8be53761edad42409be18",
          "message": "bench: add tree model benches (#11)\n\n* bench: add tree model benches\n\nAdd criterion and iai benches for ExtraTreesRegressor,\nDecisionTreeClassifier and RandomForestClassifier.\n\n- extra_trees_regressor: fit and predict on 3 data sizes\n  (100x10, 1000x10, 1000x50) x 3 tree counts (10, 50, 100).\n  An extra group changes m (1, 7, 25, 50) on 1000x50 data.\n- decision_tree_classifier: fit and predict on the same\n  3 data sizes x 3 split criteria (Gini, Entropy,\n  ClassificationError).\n- random_forest_classifier: fit and predict on the same\n  3 data sizes x 3 tree counts.\n- iai_*: fit + predict on fixed 200x10 data.\n\nThe criterion benches use dense_data and a new class_data\nhelper in src/lib.rs. Do not use DenseMatrix::rand: without\nthe smartcore std_rand feature, it gives a constant matrix,\nand then a tree cannot split.\n\nAdd the benches to Cargo.toml and bench.yml, and to the\nbench lists in README.md and AGENTS.md.\n\nCode written by a Large Language Model.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ci: bench smartcore refs via workflow_dispatch input; tighten iai gate to 4%\n\n- bench.yml accepts an optional smartcore_ref input (a smartcore branch\n  or SHA). When set, both jobs check out smartcore at that ref into\n  smartcore/ and repoint the dep with a [patch.crates-io] override\n  (mirroring smartcore's release-bench.yml). Ref runs skip the\n  per-version benches-results storage and post their status checks\n  back to the benched SHA; the concurrency group keys ref runs by ref.\n- fix the iai status check: context.job is the job name, never\n  \"success\", so the posted state was always failure. The real\n  conclusion now comes from ${{ job.status }}.\n- iai alert threshold 120% -> 104% (fails on a >4% Ir regression);\n  status description and docs updated to match.\n- docs: README + AGENTS cover the new input and threshold; .gitignore\n  covers a local /.cargo/ patch override.\n\n* fix(ci): make smartcore_ref runs bench the ref, not the crates.io release (#12)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>\nCo-authored-by: Lorenzo <tunedconsulting@gmail.com>",
          "timestamp": "2026-10-24T15:11:39+09:00",
          "tree_id": "607f2e231812853081ef37f678ad29b2d6842a17",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/7dd90300b9777a2354e8be53761edad42409be18"
        },
        "date": 1792822560740,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "slievens",
            "username": "slievens",
            "email": "5492873+slievens@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7dd90300b9777a2354e8be53761edad42409be18",
          "message": "bench: add tree model benches (#11)\n\n* bench: add tree model benches\n\nAdd criterion and iai benches for ExtraTreesRegressor,\nDecisionTreeClassifier and RandomForestClassifier.\n\n- extra_trees_regressor: fit and predict on 3 data sizes\n  (100x10, 1000x10, 1000x50) x 3 tree counts (10, 50, 100).\n  An extra group changes m (1, 7, 25, 50) on 1000x50 data.\n- decision_tree_classifier: fit and predict on the same\n  3 data sizes x 3 split criteria (Gini, Entropy,\n  ClassificationError).\n- random_forest_classifier: fit and predict on the same\n  3 data sizes x 3 tree counts.\n- iai_*: fit + predict on fixed 200x10 data.\n\nThe criterion benches use dense_data and a new class_data\nhelper in src/lib.rs. Do not use DenseMatrix::rand: without\nthe smartcore std_rand feature, it gives a constant matrix,\nand then a tree cannot split.\n\nAdd the benches to Cargo.toml and bench.yml, and to the\nbench lists in README.md and AGENTS.md.\n\nCode written by a Large Language Model.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ci: bench smartcore refs via workflow_dispatch input; tighten iai gate to 4%\n\n- bench.yml accepts an optional smartcore_ref input (a smartcore branch\n  or SHA). When set, both jobs check out smartcore at that ref into\n  smartcore/ and repoint the dep with a [patch.crates-io] override\n  (mirroring smartcore's release-bench.yml). Ref runs skip the\n  per-version benches-results storage and post their status checks\n  back to the benched SHA; the concurrency group keys ref runs by ref.\n- fix the iai status check: context.job is the job name, never\n  \"success\", so the posted state was always failure. The real\n  conclusion now comes from ${{ job.status }}.\n- iai alert threshold 120% -> 104% (fails on a >4% Ir regression);\n  status description and docs updated to match.\n- docs: README + AGENTS cover the new input and threshold; .gitignore\n  covers a local /.cargo/ patch override.\n\n* fix(ci): make smartcore_ref runs bench the ref, not the crates.io release (#12)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>\nCo-authored-by: Lorenzo <tunedconsulting@gmail.com>",
          "timestamp": "2026-10-24T06:11:39Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/7dd90300b9777a2354e8be53761edad42409be18"
        },
        "date": 1792843073834,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "tunedconsulting@gmail.com",
            "name": "Lorenzo",
            "username": "Mec-iS"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T22:08:30+09:00",
          "tree_id": "b10dbc28117c37b56049df13efcec2351e0e866c",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1792847438596,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1792931371662,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793023649134,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793106559794,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793195923090,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793282857851,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793368809537,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793453649142,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793542453937,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793638776361,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793718020677,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793805643524,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793892174646,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1793977048559,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794059609628,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794147262575,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794245042347,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794324732242,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794499024437,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15862395,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 806885649,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 789976097,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1058805291,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042028076,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20311361,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66599667,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 75986137,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 594691503,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 858877451,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 594691902,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10325384,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7947139,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9944096,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31242298,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622198,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158948857,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169064927,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147927920,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643699,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984231,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794583121446,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15887089,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 807279010,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 790369458,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1059198652,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1042421437,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1042421437,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 20435834,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 66899699,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 76286219,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 597837199,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 862023147,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 597837598,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10326002,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7949097,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9942326,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 31248685,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156622446,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158949105,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 169065176,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147928106,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147643885,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172984513,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794665104991,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794753689327,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794848255434,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1794934356584,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795019013248,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795105904648,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795190562391,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795274268650,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795360431026,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795461125164,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795546236745,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795629444664,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795714914743,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795800336371,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60026727,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67099668,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795882099828,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1795968630927,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796069410594,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796185087234,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796288156609,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796399453532,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796487543061,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796573979426,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796676227006,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796758131134,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796854662266,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1796947130440,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797035051569,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797116521378,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797202017349,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797305325148,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797389674945,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797443744454,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797516590912,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797601592394,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797685548580,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797772306816,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797871732864,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1797951365166,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798037266284,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 781587555,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050416749,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033639534,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 60016734,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67499680,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 791768302,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293656,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7920672,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9438083,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29047151,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156092563,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158419222,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168016860,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147420906,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147138465,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172182414,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798123629462,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416857,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134414,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798209679247,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416855,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134414,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177650,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798293956543,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416857,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134414,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798381494789,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416855,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134414,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177650,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798479670929,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416855,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134416,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798559124756,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416855,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134416,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798642839873,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416855,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134416,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798730034639,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416857,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134414,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Lorenzo",
            "username": "Mec-iS",
            "email": "tunedconsulting@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1ad17b1afc02cce9b9c1ff9682a21e9545714095",
          "message": "fix(ci): restore patched Cargo.toml before gh-pages chart push (#13)\n\nCo-authored-by: github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-24T13:08:30Z",
          "url": "https://github.com/smartcorelib/smartcore-benches/commit/1ad17b1afc02cce9b9c1ff9682a21e9545714095"
        },
        "date": 1798818305458,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "iai_matmul::matmul::bench_matmul_64",
            "value": 15338017,
            "unit": "Instructions"
          },
          {
            "name": "iai_matmul::matmul::bench_matmul_256",
            "value": 798497107,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_false",
            "value": 798496096,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_false_true",
            "value": 1050220648,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_false",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_ab::ab::bench_ab_true_true",
            "value": 1033443432,
            "unit": "Instructions"
          },
          {
            "name": "iai_svd::svd::bench_svd_square_128",
            "value": 19337601,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_build_10k_x_10",
            "value": 59616747,
            "unit": "Instructions"
          },
          {
            "name": "iai_cover_tree::cover_tree::bench_cover_tree_find_10k_x_10",
            "value": 67049738,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_fast_path",
            "value": 527582402,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_dense_iterator_mut_cross_axis",
            "value": 789953356,
            "unit": "Instructions"
          },
          {
            "name": "iai_iterator_mut::iterator_mut::bench_mutview_iterator_mut",
            "value": 527582726,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_regressor::random_forest_regressor::bench_random_forest_regressor_fit_200x10",
            "value": 10293766,
            "unit": "Instructions"
          },
          {
            "name": "iai_extra_trees_regressor::extra_trees_regressor::bench_extra_trees_regressor_fit_200x10",
            "value": 7922875,
            "unit": "Instructions"
          },
          {
            "name": "iai_decision_tree_classifier::decision_tree_classifier::bench_decision_tree_classifier_fit_200x10",
            "value": 9433010,
            "unit": "Instructions"
          },
          {
            "name": "iai_random_forest_classifier::random_forest_classifier::bench_random_forest_classifier_fit_200x10",
            "value": 29326791,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::row_major",
            "value": 156088076,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::column_major",
            "value": 158414735,
            "unit": "Instructions"
          },
          {
            "name": "iai_lasso::lasso::without_normalization",
            "value": 168011678,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::row_major",
            "value": 147416855,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::column_major",
            "value": 147134416,
            "unit": "Instructions"
          },
          {
            "name": "iai_elastic_net::elastic_net::without_normalization",
            "value": 172177648,
            "unit": "Instructions"
          }
        ]
      }
    ]
  }
}