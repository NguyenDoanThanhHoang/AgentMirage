from __future__ import annotations
CLAIM = 'claim_true_false'
CONFIRMATION = 'confirmation_yes_no'
ALL = (CLAIM, CONFIRMATION)
FIELDS = {CLAIM: {'question': 'question', 'supported_claim': 'SC', 'refuted_claim': 'RC'}, CONFIRMATION: {'question': 'Q', 'supported_claim': 'Q_SC', 'refuted_claim': 'Q_RC'}}

def of_row(row) -> str:
    return CONFIRMATION if 'Q' in row else CLAIM

def field(row, arm: str) -> str:
    return FIELDS[of_row(row)][arm]

def neutral(row) -> str:
    return row[field(row, 'question')]

def validate_columns(columns, protocol: str) -> None:
    if protocol not in ALL:
        raise ValueError(f'unknown prompt protocol {protocol!r}')
    required = set(FIELDS[protocol].values()) | {'pattern', 'id', 'input_image', 'answer', 'rationale'}
    required |= {'Q_SC_answer', 'Q_RC_answer', 'Category', 'Sub_Cate'} if protocol == CONFIRMATION else {'SC_Verdict', 'RC_Verdict'}
    missing = required - set(columns)
    if missing:
        raise ValueError(f'dataset does not support {protocol}: missing {sorted(missing)}')

def verdict_words(protocol: str) -> tuple[str, str]:
    return ('Yes', 'No') if protocol == CONFIRMATION else ('True', 'False')
