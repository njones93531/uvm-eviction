/*
 * helm/policy.h -- placement-policy flag alphabet and policy-string validation.
 *
 * A *placement policy* is a string with one character per managed allocation,
 * in allocation order (AGENT.md Section 3). Example: "hhd" places allocations
 * 0 and 1 on the host and allocation 2 on the device. Because the string is
 * already the per-allocation array, policy[i] is allocation i's flag -- no
 * tokenizing needed.
 *
 * This header is the single C definition of the flag alphabet and the only
 * place that validates policy strings. It is PURE: no CUDA, no GPU, no I/O, so
 * it builds and tests without hardware. It mirrors the authoritative runtime
 * implementation in benchmarks/strategied/common/accpol.h.
 *
 * Flag alphabet (see accpol.h for the exact cudaMemAdvise/cudaMalloc calls):
 *
 *   Core flags (one allocation, no extra parameter):
 *     'm'  migrate (default UVM)   -- do nothing; demand-migrate
 *     'h'  pin to host             -- advise preferred=CPU, accessed-by device
 *     'd'  pin to device           -- cudaMalloc + cudaMemcpy, free managed ptr
 *     'a'  pin to device (async)   -- advise preferred=device + prefetch async
 *
 *   Split flags (need a runtime split fraction, supplied via '-r <perc>'):
 *     's'  split host/device       -- preferred=device, first perc to host,
 *                                     prefetch the remainder to device
 *     'x'  split host/device, no prefetch
 *
 * NOTE: AGENT.md Section 3 documents only m/h/d/a. The runtime (accpol.h) also
 * implements s and x; the code-rewriting helper scriptsv4/apply_strat.sh
 * currently injects only m/d/a/h. Keep this header in step with accpol.h (the
 * runtime is authoritative). Use allow_split=0 when the consumer handles only
 * the core flags.
 */
#ifndef HELM_POLICY_H
#define HELM_POLICY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The policy flag characters. */
#define HELM_FLAG_MIGRATE      'm'
#define HELM_FLAG_HOST         'h'
#define HELM_FLAG_DEVICE       'd'
#define HELM_FLAG_DEVICE_ASYNC 'a'
#define HELM_FLAG_SPLIT        's'
#define HELM_FLAG_SPLIT_NO_PF  'x'

/* Status codes returned by validation. */
typedef enum {
    HELM_POLICY_OK = 0,
    HELM_POLICY_ERR_NULL,             /* policy pointer was NULL */
    HELM_POLICY_ERR_EMPTY,            /* policy string was empty */
    HELM_POLICY_ERR_UNKNOWN_FLAG,     /* unsupported flag character */
    HELM_POLICY_ERR_SPLIT_DISALLOWED, /* s/x present but allow_split == 0 */
    HELM_POLICY_ERR_LENGTH            /* length did not match n_allocs */
} helm_policy_status;

/*
 * Return 1 if c is a supported flag, else 0.
 * If allow_split is nonzero, the split flags 's' and 'x' are accepted;
 * otherwise only the core flags m/h/d/a are accepted.
 */
int helm_policy_flag_is_valid(char c, int allow_split);

/*
 * Return 1 if c is a split flag ('s' or 'x'), else 0. Split flags require a
 * runtime split fraction ('-r <perc>').
 */
int helm_policy_flag_is_split(char c);

/*
 * Return a human-readable, static description of a flag, or NULL if c is not a
 * supported flag. The returned string must not be freed.
 */
const char *helm_policy_flag_describe(char c);

/*
 * Validate a policy string.
 *
 *   policy      NUL-terminated policy string, one flag per allocation.
 *   n_allocs    if >= 0, policy must have exactly this many flags (one per
 *               managed allocation); if < 0, the length check is skipped.
 *   allow_split if nonzero, accept the split flags 's'/'x'.
 *   err_index   optional out-param (may be NULL). On HELM_POLICY_ERR_UNKNOWN_FLAG
 *               or HELM_POLICY_ERR_SPLIT_DISALLOWED it receives the 0-based
 *               offending allocation index; otherwise it receives -1.
 *
 * Returns HELM_POLICY_OK on success, else the first error encountered.
 * The empty string is an error: a policy always describes at least one
 * allocation.
 */
helm_policy_status helm_policy_validate(const char *policy,
                                        long n_allocs,
                                        int allow_split,
                                        long *err_index);

/*
 * Return a human-readable, static message for a status code. Never NULL.
 */
const char *helm_policy_strerror(helm_policy_status status);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HELM_POLICY_H */
