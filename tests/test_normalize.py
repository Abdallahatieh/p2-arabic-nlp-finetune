from arnlp.normalize import normalize_ar


def test_hamza_and_diacritics():
    assert normalize_ar("إِنَّ الأَمْرَ") == "ان الامر"


def test_tatweel():
    assert normalize_ar("جمـــيل") == "جميل"


def test_alef_maqsura():
    assert normalize_ar("على مستوى") == "علي مستوي"


def test_taa_marbuta_only_when_asked():
    assert normalize_ar("مدرسة") == "مدرسة"
    assert normalize_ar("مدرسة", fold_taa=True) == "مدرسه"


def test_extra_spaces():
    assert normalize_ar("  مرحبا    بك  ") == "مرحبا بك"
