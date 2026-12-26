from article_rag.extract import quote_page

PAGES = ["The ﬁlter has 5 % band-\nwidth.", "Loss is −1.2 dB."]


def test_quote_survives_pdf_noise():
    assert quote_page("filter has 5% bandwidth", PAGES, 1) == 1
    assert quote_page("loss is -1.2 dB", PAGES, 1) == 2  # right quote, wrong claimed page


def test_invented_quote_is_caught():
    assert quote_page("Loss is 1.3 dB", PAGES, 2) is None
    assert quote_page("  ", PAGES, 1) is None
