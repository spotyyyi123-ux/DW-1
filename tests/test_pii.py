from dw1.pii import mask


def test_mask_email():
    assert mask("пишите на user@example.com пожалуйста") == "пишите на [EMAIL] пожалуйста"


def test_mask_phone():
    assert mask("тел: +7 999 123-45-67") == "тел: [PHONE]"


def test_mask_card():
    assert mask("карта 4111 1111 1111 1111") == "карта [CARD]"


def test_mask_none_and_plain():
    assert mask("") == ""
    assert mask("обычный текст без данных") == "обычный текст без данных"
