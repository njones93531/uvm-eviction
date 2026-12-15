/*
 * policy.c -- implementation of the placement-policy flag alphabet and
 * policy-string validation declared in helm/policy.h.
 *
 * Pure C: no CUDA, no GPU, no I/O. See the header for the flag alphabet and
 * the authoritative runtime reference (strategied/common/accpol.h).
 */
#include "helm/policy.h"

#include <stddef.h>

int helm_policy_flag_is_split(char c)
{
    return c == HELM_FLAG_SPLIT || c == HELM_FLAG_SPLIT_NO_PF;
}

int helm_policy_flag_is_valid(char c, int allow_split)
{
    switch (c) {
    case HELM_FLAG_MIGRATE:
    case HELM_FLAG_HOST:
    case HELM_FLAG_DEVICE:
    case HELM_FLAG_DEVICE_ASYNC:
        return 1;
    case HELM_FLAG_SPLIT:
    case HELM_FLAG_SPLIT_NO_PF:
        return allow_split ? 1 : 0;
    default:
        return 0;
    }
}

const char *helm_policy_flag_describe(char c)
{
    switch (c) {
    case HELM_FLAG_MIGRATE:
        return "migrate (default UVM demand paging)";
    case HELM_FLAG_HOST:
        return "pin to host (preferred=CPU, accessed-by device)";
    case HELM_FLAG_DEVICE:
        return "pin to device (cudaMalloc + copy, free managed ptr)";
    case HELM_FLAG_DEVICE_ASYNC:
        return "pin to device, async (advise preferred=device + prefetch)";
    case HELM_FLAG_SPLIT:
        return "split host/device (first perc host, prefetch rest to device)";
    case HELM_FLAG_SPLIT_NO_PF:
        return "split host/device, no prefetch";
    default:
        return NULL;
    }
}

helm_policy_status helm_policy_validate(const char *policy,
                                        long n_allocs,
                                        int allow_split,
                                        long *err_index)
{
    long i;

    if (err_index != NULL)
        *err_index = -1;

    if (policy == NULL)
        return HELM_POLICY_ERR_NULL;
    if (policy[0] == '\0')
        return HELM_POLICY_ERR_EMPTY;

    for (i = 0; policy[i] != '\0'; i++) {
        char c = policy[i];
        if (helm_policy_flag_is_valid(c, allow_split))
            continue;

        if (err_index != NULL)
            *err_index = i;
        /* Distinguish "known split flag, but split disallowed" from a flag
         * that is not in the alphabet at all. */
        if (!allow_split && helm_policy_flag_is_split(c))
            return HELM_POLICY_ERR_SPLIT_DISALLOWED;
        return HELM_POLICY_ERR_UNKNOWN_FLAG;
    }

    /* i is now the flag count. */
    if (n_allocs >= 0 && i != n_allocs)
        return HELM_POLICY_ERR_LENGTH;

    return HELM_POLICY_OK;
}

const char *helm_policy_strerror(helm_policy_status status)
{
    switch (status) {
    case HELM_POLICY_OK:
        return "ok";
    case HELM_POLICY_ERR_NULL:
        return "policy string is NULL";
    case HELM_POLICY_ERR_EMPTY:
        return "policy string is empty (expected one flag per allocation)";
    case HELM_POLICY_ERR_UNKNOWN_FLAG:
        return "unknown policy flag (supported: m, h, d, a, s, x)";
    case HELM_POLICY_ERR_SPLIT_DISALLOWED:
        return "split flag (s/x) used where only core flags are allowed";
    case HELM_POLICY_ERR_LENGTH:
        return "policy length does not match the allocation count";
    default:
        return "unrecognized status code";
    }
}
