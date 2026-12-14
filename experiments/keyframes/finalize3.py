"""Assemble the dashboards and reports and audit them. Public project documents are opt-in and owned by this run alone."""

from reportbase3 import *
import argparse


def make_reports(mirror=False):
    import check_published3, audit_order3, manifest3, dashboard3, order_review3
    import report_main3, report_methods3, report_pages3, report_chrono3, report_guide3, verify_pages3

    if mirror and ROOT.name != "keyframes_20261212":
        raise ValueError("The public mirror is owned by the original research folder")
    check_published3.check()
    audit_order3.main()
    order_review3.build()
    dashboard3.build()
    manifest3.inventory()
    report_main3.main()
    report_methods3.result()
    report_pages3.gallery()
    report_pages3.errors()
    report_pages3.review()
    report_chrono3.main()
    report_guide3.main()
    verify_pages3.check(False)
    if mirror:
        publish()
        verify_pages3.check(True)
    manifest3.inventory()
    assert (
        sha(ROOT / "dashboard/index.html") == read(ROOT / "verification/dashboard.json")["sha256"]
    )
    assert len(read(ROOT / "verification/render.json")["endpoints"]) == len(NAMES)
    print(
        "Checked",
        len(NAMES),
        "reports; project mirror updated" if mirror else "reports; no web access",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mirror", action="store_true")
    a = p.parse_args()
    make_reports(a.mirror)
