# Condition → prompt mapping (11 conditions, 8 distinct prompts)

| condition | prompt id | instruction | #demos | prompt sha256 (first 16) |
|---|---|---|---|---|
| D_seed0 | P00 | I07 | 3 | 136621ee0fc930bd |
| E_seed0 | P01 | I07 | 3 | 42d1693b405171f4 |
| C_seed0 | P02 | I00 | 6 | 4a5a0e32a3f46ac0 |
| D_seed1 | P03 | I04 | 0 | 6446bedecd0f3262 |
| E_seed1 | P03 | I04 | 0 | 6446bedecd0f3262 |
| C_seed1 | P04 | I00 | 6 | 5394f69f29252d0d |
| D_seed2 | P03 | I04 | 0 | 6446bedecd0f3262 |
| E_seed2 | P05 | I07 | 3 | fe613a7b588021d0 |
| C_seed2 | P06 | I00 | 6 | 7b7c488f9c9ce074 |
| A | P07 | I00 | 0 | b69a48af89bda049 |
| B | P03 | I04 | 0 | 6446bedecd0f3262 |

Instruction families: {'I07': ['P00', 'P01', 'P05'], 'I00': ['P02', 'P04', 'P06', 'P07'], 'I04': ['P03']}
Shared demonstration ids between prompts: {'P01~P02': ['tw_train_37095'], 'P01~P05': ['tw_train_37095'], 'P02~P05': ['tw_train_37095']}

Distinct prompts are NOT independent evidence units: shared instruction text, overlapping demonstrations, one model, one proposal seed, one dataset pair.
