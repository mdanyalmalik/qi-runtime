# Check validation apps

Minimal apps on the modified runtime's package, used only to check that eval/checks/ pass a correct solution (and so
that a failing run is the run's, not the checker's). Not given to agents; not examples. T3's app batches in the
application (a loop over generateSpeech), which exercises the check's comparisons but is *not* a solution to T3 (T3
needs a library change).

    node eval/check-validation/setup.mjs <t1|t2|t3> <workspace>   # builds a workspace: runtime → this checkout, app/serve
    node eval/checks/<t>.mjs <workspace>
