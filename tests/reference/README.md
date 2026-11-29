# Reference code for tests

`autodan_pre_rounds.py` is `dcorr/attacks/autodan.py` as it stood before the guard-rounds
refactor (sha256 550f6dc5b2991633611a474ce83d5a4849acdb1a69672712ce87a0463a3eb843).
`tests/test_guard_rounds.py` checks that the current attack returns identical records for
every safeguard without an expensive constraint. It is test input only and is never imported
by the library.
