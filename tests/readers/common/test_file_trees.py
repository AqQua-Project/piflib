import io
import logging
import tarfile
import zipfile
from pathlib import Path

import pytest

from piflib.readers.common.file_trees import (
    ArchiveTree,
    Subtree,
    _archive_members,
    _ArchiveSubtree,
    _Glob,
    _glob_archive_listing,
    _members_by_name,
    _open_member_archive,
    _rebase_members,
    discover_files_by_pattern,
    discover_paths_by_pattern,
    open_file_tree,
)


def test_discover_paths_by_pattern_drops_matches_nested_in_a_match(tmp_path, caplog):
    for name in ("cruise_1/cruise_1_raw/a.tif", "cruise_1/b.tif", "cruise_2/c.tif"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    config = {"glob": "cruise_*", "recursive": True}

    with caplog.at_level(logging.WARNING):
        found = discover_paths_by_pattern(config, tmp_path)

    assert sorted(p.relative_to(tmp_path) for p in found) == [
        Path("cruise_1"),
        Path("cruise_2"),
    ]
    assert "skipping 1 of 3 glob matches" in caplog.text


def test_discover_paths_by_pattern_skips_appledouble_files(tmp_path):
    for name in ("img_1.png", "._img_1.png", "sub/img_2.png", "sub/._img_2.png"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    found = discover_paths_by_pattern({"glob": "*.png", "recursive": True}, tmp_path)
    assert sorted(p.relative_to(tmp_path) for p in found) == [
        Path("img_1.png"),
        Path("sub/img_2.png"),
    ]


def test_discover_paths_by_pattern_judges_only_parts_below_the_base(tmp_path):
    base = tmp_path / "._unusual_but_real_root"
    base.mkdir()
    (base / "img.png").touch()
    found = discover_paths_by_pattern({"glob": "*.png"}, base)
    assert found == [base / "img.png"]


@pytest.mark.parametrize("base", [".", "data"])
def test_discover_paths_by_pattern_in_a_relative_directory(tmp_path, monkeypatch, base):
    monkeypatch.chdir(tmp_path)
    for name in ("data/b/2.png", "data/a/1.png", "data/c.png"):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).touch()

    found = discover_paths_by_pattern({"glob": "*.png", "recursive": True}, Path(base))

    assert [str(p) for p in found] == ["data/a/1.png", "data/b/2.png", "data/c.png"]


@pytest.mark.parametrize("glob", ["*", "**/*"])
def test_discover_files_by_pattern_keeps_files_in_matched_directories(
    tmp_path, caplog, glob
):
    for name in ("y.jpg", "sub/x.jpg", "sub/deeper/z.jpg", "sub/._x.jpg"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    with caplog.at_level(logging.WARNING):
        found = discover_files_by_pattern({"glob": glob, "recursive": True}, tmp_path)

    assert [p.relative_to(tmp_path).as_posix() for p in found] == [
        "sub/deeper/z.jpg",
        "sub/x.jpg",
        "y.jpg",
    ]
    assert "inside another match" not in caplog.text


def test_discover_paths_by_pattern_never_returns_the_searched_directory(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    assert discover_paths_by_pattern({"glob": "**"}, Path(".")) == [Path("data")]


def _members(names):
    return _archive_members(((n, n.endswith("/")) for n in names), "test")


def _glob_listing(names, config, root=""):
    """``_glob_archive_listing`` of zip-style names below ``root``, with each
    match as its path ending in "/" for a directory, and the names of its
    members in place of their positions."""
    members = _rebase_members(_members(names), root)
    return [
        (m.path + ("/" if m.is_dir else ""), [names[i] for i in indices])
        for m, indices in _glob_archive_listing(members, config, "test").items()
    ]


def test_glob_archive_listing_groups_single_file_matches():
    names = [
        "1670000000/0000000000.tar",
        "1670000000/config.xml",
        "1670000100/0000000000.tar",
        "1670000100/config.xml",
    ]
    assert _glob_listing(names, {"glob": "*/0000000000.tar"}) == [
        ("1670000000/0000000000.tar", ["1670000000/0000000000.tar"]),
        ("1670000100/0000000000.tar", ["1670000100/0000000000.tar"]),
    ]


def test_glob_archive_listing_groups_directory_subtrees():
    names = [
        "Zooscan_1/",
        "Zooscan_1/a.tif",
        "Zooscan_1/b.tif",
        "Zooscan_2/",
        "Zooscan_2/a.tif",
    ]
    assert _glob_listing(names, {"glob": "Zooscan_*"}) == [
        ("Zooscan_1/", ["Zooscan_1/", "Zooscan_1/a.tif", "Zooscan_1/b.tif"]),
        ("Zooscan_2/", ["Zooscan_2/", "Zooscan_2/a.tif"]),
    ]


def test_glob_archive_listing_trailing_slash_matches_only_directories():
    # "b2/" is an empty directory, known only by its entry
    names = ["b1/x.png", "b2/", "f.png"]
    assert _glob_listing(names, {"glob": "*/"}) == [
        ("b1/", ["b1/x.png"]),
        ("b2/", ["b2/"]),
    ]


def test_glob_archive_listing_matches_below_root():
    names = ["wu/", "wu/b1/x.png", "wu/b2/y.png", "wu/._b3", "wu_2/b4/z.png"]
    assert _glob_listing(names, {"glob": "*"}, root="wu/") == [
        ("b1/", ["wu/b1/x.png"]),
        ("b2/", ["wu/b2/y.png"]),
    ]


# Awkward but legitimate content: matches inside matches, a directory named
# like its parent, macOS metadata, hidden and special names, and plain files
# next to the data.
_TREE = [
    "A/x.png",
    "A/b/y.png",
    "A/b/c/z.png",
    "B/x.png",
    "B/._x.png",
    "__MACOSX/B/._x.png",
    ".DS_Store",
    "C/.DS_Store",
    "C/d/e.png",
    ".hidden/h.png",
    "README.txt",
    "top.png",
    "D/D/n.png",
    "E.zip",
    "sp ace/s.png",
    "br[ack]et/x.png",
]
_PATTERNS = [
    "*",
    "*/",
    "**",
    "**/",
    "*/*",
    "**/*",
    "**/*.png",
    "*.png",
    "A",
    "A/",
    "A/*",
    "A/**",
    "./A",
    "A//b",
    "**/b",
    "b",
    "D",
    "D/*",
    "?",
    "[AB]",
    "*.zip",
    "C/d",
    "x.png",
]


def _directories(paths):
    return sorted({str(Path(p).parent) for p in paths} - {"."}, key=len)


def _write_archive(path: Path, tree: Path, variant: str, prefix: str) -> None:
    """Archive ``tree`` with every name prefixed, the way different tools do."""
    files = sorted(str(p.relative_to(tree)) for p in tree.rglob("*") if p.is_file())
    with_dirs = variant in ("tar", "tar.gz", "zip")
    entries = [(d + "/", None) for d in _directories(files)] if with_dirs else []
    entries += [(f, tree / f) for f in files]
    if variant.startswith("tar"):
        with tarfile.open(path, "w:gz" if variant == "tar.gz" else "w") as tf:
            for name, source in entries:
                info = tarfile.TarInfo(prefix + name.rstrip("/"))
                if source is None:
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)
                else:
                    data = source.read_bytes()
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
    else:
        with zipfile.ZipFile(path, "w") as zf:
            for name, source in entries:
                zf.writestr(
                    prefix + name, b"" if source is None else source.read_bytes()
                )


def _files_below(path: Path) -> set[str]:
    if path.is_file():
        return {path.name}
    return {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "variant", ["tar", "tar.gz", "tar-files-only", "zip", "zip-files-only"]
)
@pytest.mark.parametrize("prefix", ["", "./", "/", "wu/", "./wu/", "/wu/"])
def test_archive_globs_match_and_extract_as_on_the_file_system(
    tmp_path, variant, prefix
):
    """Every glob finds the same matches with the same content in an archive
    as ``discover_paths_by_pattern`` finds in the extracted tree, whatever the
    tool that wrote the archive did with member names."""
    tree = tmp_path / "tree"
    for name in _TREE:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(name)
    archive = tmp_path / f"archive.{variant.split('-')[0]}"
    _write_archive(archive, tree, variant, prefix)
    root = "wu/" if "wu/" in prefix else ""

    dest = tmp_path / "extracted"
    with _open_member_archive(
        archive, archive.suffix.lstrip(".") if variant != "tar.gz" else "tar"
    ) as (members, extract):
        extract(str(dest), range(len(members)))
        # every member is where its path says, and nothing else was extracted
        assert {str(Path(*m.parts)) for m in members if not m.is_dir and m.parts} == {
            str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()
        }

        for pattern in _PATTERNS:
            for recursive in (False, True):
                config = {"glob": pattern, "recursive": recursive}
                expected = {
                    str(p.relative_to(tree)): _files_below(p)
                    for p in discover_paths_by_pattern(config, tree)
                }
                found = {
                    m.path: {
                        str(Path(*members[i].parts).relative_to(Path(root, m.path)))
                        if m.is_dir
                        else Path(m.path).name
                        for i in indices
                        if not members[i].is_dir
                    }
                    for m, indices in _glob_archive_listing(
                        _rebase_members(members, root), config, archive
                    ).items()
                }
                assert found == expected, config


@pytest.mark.parametrize("glob", ["/A", "../A", "A/../B", "", ".", "./"])
def test_glob_must_match_below_the_searched_directory(glob):
    with pytest.raises(ValueError, match="glob"):
        _Glob.from_config({"glob": glob})


def test_archive_members_with_dot_dot_are_never_matched(caplog):
    with caplog.at_level(logging.WARNING):
        members = _members(["A/x.png", "A/../escape.png", "../up.png"])
    assert [m.parts for m in members] == [("A", "x.png"), (), ()]
    assert "skipping 2 members with '..'" in caplog.text
    assert _glob_archive_listing(members, {"glob": "*", "recursive": True}, "") == {
        ("A", True): [0]
    }


@pytest.mark.parametrize("format_type", ["tar", "zip"])
def test_open_member_archive_extracts_selected_members(tmp_path, format_type):
    source = tmp_path / "source"
    (source / "d").mkdir(parents=True)
    (source / "d" / "a.txt").write_text("a")
    (source / "e.txt").write_text("e")
    archive = tmp_path / f"archive.{format_type}"
    if format_type == "tar":
        with tarfile.open(archive, "w") as tf:
            tf.add(source / "d", arcname="d")
            tf.add(source / "e.txt", arcname="e.txt")
    else:
        with zipfile.ZipFile(archive, "w") as zf:
            zf.write(source / "d", "d")
            zf.write(source / "d" / "a.txt", "d/a.txt")
            zf.write(source / "e.txt", "e.txt")

    dest = tmp_path / "dest"
    with _open_member_archive(archive, format_type) as (members, extract):
        assert sorted(members) == [
            (("d",), True),
            (("d", "a.txt"), False),
            (("e.txt",), False),
        ]
        extract(str(dest), [members.index((("d", "a.txt"), False))])

    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*")) == [
        "d",
        "d/a.txt",
    ]


@pytest.mark.parametrize(
    ("variant", "archive_at"), [("zip", ""), ("tar.gz", ""), ("zip", "wu/")]
)
def test_archive_trees_give_the_subtrees_of_the_extracted_directory(
    tmp_path, variant, archive_at
):
    tree = tmp_path / "tree"
    for name in _TREE:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(name)
    archive = tmp_path / f"archive.{variant}"
    _write_archive(archive, tree, variant, prefix=archive_at)

    with open_file_tree(tree) as on_disk, open_file_tree(archive, archive_at) as listed:
        assert isinstance(listed, ArchiveTree)
        for pattern in _PATTERNS:
            for recursive in (False, True):
                config = {"glob": pattern, "recursive": recursive}
                expected = {
                    m.path: (m.is_dir, _files_below(subtree.materialize()))
                    for m, subtree in on_disk.glob(config).items()
                }
                found = {}
                for m, subtree in listed.glob(config).items():
                    assert subtree.path == archive / archive_at / m.path
                    found[m.path] = (m.is_dir, _files_below(subtree.materialize()))
                    subtree.cleanup()
                assert found == expected, config


def test_a_subtree_is_extracted_once_on_first_use_and_removed_on_cleanup(tmp_path):
    extracted_into = []

    def extract(dest: Path) -> Path:
        extracted_into.append(dest)
        (dest / "x.png").touch()
        return dest

    subtree = _ArchiveSubtree(tmp_path / "workunit.tar", extract)
    assert extracted_into == []
    on_disk = subtree.materialize()
    assert subtree.materialize() == on_disk
    assert extracted_into == [on_disk]
    assert (on_disk / "x.png").is_file()

    subtree.cleanup()
    assert not on_disk.exists()
    assert subtree.path == tmp_path / "workunit.tar"


def test_a_subtree_that_fails_to_extract_leaves_nothing_behind(tmp_path):
    extracted_into = []

    def extract(dest: Path) -> Path:
        extracted_into.append(dest)
        (dest / "partial.png").touch()
        raise tarfile.ReadError("truncated")

    with pytest.raises(tarfile.ReadError):
        _ArchiveSubtree(tmp_path / "workunit.tar", extract).materialize()
    assert not extracted_into[0].exists()


def test_a_subtree_on_disk_is_neither_extracted_nor_removed(tmp_path):
    subtree = Subtree(tmp_path)
    assert subtree.materialize() == tmp_path
    subtree.cleanup()
    assert tmp_path.is_dir()


def test_open_file_tree_at_an_archive_inside_a_zip(tmp_path):
    inner = tmp_path / "inner.tar"
    with tarfile.open(inner, "w") as tf:
        tf.addfile(tarfile.TarInfo("a/x.png"), io.BytesIO(b""))
    shared = tmp_path / "shared.zip"
    with zipfile.ZipFile(shared, "w") as zf:
        zf.write(inner, "in/inner.tar")

    with open_file_tree(shared, "in/inner.tar") as tree:
        whole = tree.whole()
        assert whole.path == shared / "in" / "inner.tar"
        assert _files_below(whole.materialize()) == {"a/x.png"}


def test_members_are_grouped_by_names_as_preprocessing_writes_them(caplog):
    members = _members(["./a/x.png", "./b/y.png", "c/z.png", "/.d/w.png"])
    names_by_group = {
        "b1": {"a/x.png", "d/w.png"},
        "b2": {"b/y.png", "b/missing.png"},
    }

    with caplog.at_level(logging.WARNING):
        groups = _members_by_name(members, names_by_group, "archive.tar")

    assert groups == {"b1": [0, 3], "b2": [1]}
    assert (
        "archive.tar: 1 of 2 images listed in the preprocessing metadata of b2"
        in caplog.text
    )


@pytest.mark.parametrize("kind", ["directory", "tar"])
def test_only_a_zip_archive_can_be_opened_at_a_path_inside(tmp_path, kind):
    if kind == "directory":
        shared = tmp_path / "shared"
        (shared / "wu").mkdir(parents=True)
    else:
        shared = tmp_path / "shared.tar"
        with tarfile.open(shared, "w") as tf:
            tf.addfile(tarfile.TarInfo("wu/x.png"), io.BytesIO(b""))

    for archive_at in ("wu/", "wu/inner.tar"):
        with pytest.raises(ValueError, match="not a zip archive"):
            with open_file_tree(shared, archive_at):
                pass


def test_a_cyz_file_is_read_as_the_directory_it_is_extracted_to(tmp_path, monkeypatch):
    def extract_archive(format_type, source, dest):
        assert format_type == "cyz"
        (dest / "particle-1.jpg").touch()

    monkeypatch.setattr(
        "piflib.readers.common.file_trees.extract_archive", extract_archive
    )
    cyz = tmp_path / "sample.cyz"
    cyz.touch()
    with open_file_tree(cyz) as tree:
        whole = tree.whole()
        assert whole.path == cyz
        assert _files_below(whole.materialize()) == {"particle-1.jpg"}
    assert not whole.materialize().exists()
