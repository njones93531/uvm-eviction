/*
 * test_policy.c -- GPU-free unit tests for helm/policy.
 *
 * No external framework: a tiny assert harness that prints ok/FAIL per check
 * and exits nonzero if any failed.
 *
 *   make -C src/core test        (build the lib + run these)
 */
#include "helm/policy.h"

#include <stdio.h>
#include <string.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                      \
    do {                                                                 \
        g_checks++;                                                      \
        if (!(cond)) {                                                   \
            g_failures++;                                                \
            printf("FAIL %s:%d  CHECK(%s)\n", __FILE__, __LINE__, #cond);\
        }                                                                \
    } while (0)

static void test_flag_is_valid(void)
{
    /* Core flags valid regardless of allow_split. */
    CHECK(helm_policy_flag_is_valid('m', 0));
    CHECK(helm_policy_flag_is_valid('h', 0));
    CHECK(helm_policy_flag_is_valid('d', 0));
    CHECK(helm_policy_flag_is_valid('a', 0));
    CHECK(helm_policy_flag_is_valid('m', 1));

    /* Split flags only valid when allow_split. */
    CHECK(!helm_policy_flag_is_valid('s', 0));
    CHECK(!helm_policy_flag_is_valid('x', 0));
    CHECK(helm_policy_flag_is_valid('s', 1));
    CHECK(helm_policy_flag_is_valid('x', 1));

    /* Garbage never valid. */
    CHECK(!helm_policy_flag_is_valid('z', 1));
    CHECK(!helm_policy_flag_is_valid('\0', 1));
}

static void test_flag_is_split(void)
{
    CHECK(helm_policy_flag_is_split('s'));
    CHECK(helm_policy_flag_is_split('x'));
    CHECK(!helm_policy_flag_is_split('m'));
    CHECK(!helm_policy_flag_is_split('z'));
}

static void test_flag_describe(void)
{
    const char *m = helm_policy_flag_describe('m');
    const char *h = helm_policy_flag_describe('h');
    CHECK(m != NULL && strstr(m, "migrate") != NULL);
    CHECK(h != NULL && strstr(h, "host") != NULL);
    CHECK(helm_policy_flag_describe('z') == NULL);
}

static void test_validate_basic(void)
{
    long idx = 99;
    CHECK(helm_policy_validate("hhd", -1, 1, &idx) == HELM_POLICY_OK);
    CHECK(idx == -1);
    CHECK(helm_policy_validate("m", -1, 1, NULL) == HELM_POLICY_OK);
    CHECK(helm_policy_validate("sxma", -1, 1, NULL) == HELM_POLICY_OK);
}

static void test_validate_null_and_empty(void)
{
    CHECK(helm_policy_validate(NULL, -1, 1, NULL) == HELM_POLICY_ERR_NULL);
    CHECK(helm_policy_validate("", -1, 1, NULL) == HELM_POLICY_ERR_EMPTY);
}

static void test_validate_unknown_flag_index(void)
{
    long idx = -1;
    CHECK(helm_policy_validate("hzd", -1, 1, &idx) ==
          HELM_POLICY_ERR_UNKNOWN_FLAG);
    CHECK(idx == 1); /* the 'z' is allocation 1 */
}

static void test_validate_split_disallowed(void)
{
    long idx = -1;
    CHECK(helm_policy_validate("hd", -1, 0, NULL) == HELM_POLICY_OK);
    CHECK(helm_policy_validate("hs", -1, 0, &idx) ==
          HELM_POLICY_ERR_SPLIT_DISALLOWED);
    CHECK(idx == 1);
}

static void test_validate_length(void)
{
    CHECK(helm_policy_validate("hhd", 3, 1, NULL) == HELM_POLICY_OK);
    CHECK(helm_policy_validate("hhd", 2, 1, NULL) == HELM_POLICY_ERR_LENGTH);
    CHECK(helm_policy_validate("hhd", 4, 1, NULL) == HELM_POLICY_ERR_LENGTH);
    /* n_allocs < 0 skips the length check. */
    CHECK(helm_policy_validate("hhd", -1, 1, NULL) == HELM_POLICY_OK);
}

static void test_strerror_never_null(void)
{
    int s;
    for (s = HELM_POLICY_OK; s <= HELM_POLICY_ERR_LENGTH; s++)
        CHECK(helm_policy_strerror((helm_policy_status)s) != NULL);
    /* Out-of-range still safe. */
    CHECK(helm_policy_strerror((helm_policy_status)999) != NULL);
}

int main(void)
{
    test_flag_is_valid();
    test_flag_is_split();
    test_flag_describe();
    test_validate_basic();
    test_validate_null_and_empty();
    test_validate_unknown_flag_index();
    test_validate_split_disallowed();
    test_validate_length();
    test_strerror_never_null();

    printf("\n%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures ? 1 : 0;
}
