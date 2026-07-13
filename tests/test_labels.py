from ecg_arrhythmia.labels import audit_symbols, map_symbol


def test_label_mapping_includes_paced_and_unknown_symbols():
    assert map_symbol("N") == 0
    assert map_symbol("A") == 1
    assert map_symbol("V") == 2
    assert map_symbol("F") == 3
    assert map_symbol("Q") == 4
    assert map_symbol("/") == 4


def test_symbol_audit_reports_unmapped_symbols():
    audit = audit_symbols(["N", "V", "/", "x", "x"])
    assert audit["mapped_counts"] == {0: 1, 2: 1, 4: 1}
    assert audit["unmapped_counts"] == {"x": 2}

