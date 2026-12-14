# Frozen final submission

The December 10, 2026 submission is preserved in the existing local archive
`Closing_Auction_Final_Project.zip`. The expanded `final_project/` copy was removed
after verifying every archived file against it. Use the repository's top-level
research folders for ongoing work.

The ZIP is unchanged. Its SHA-256, size, recorded source commit, and cleanup checks
are in [archive_manifest.json](archive_manifest.json). All 1,718 internal manifest
entries passed SHA-256 verification, all 1,719 archived files matched the expanded
copy, and the ZIP CRC check passed. The only expanded-only files were eleven
`.DS_Store` files, which were discarded.

The archive and any re-created `final_project/` extraction are Git-ignored. The
archive remains on this computer; it has not been uploaded to a release or external
store, and a fresh clone will not include it. Preserve or transfer this ZIP when
the complete submitted deliverable is needed. Its recorded source commit identifies
the research baseline; the ZIP also includes local deliverables beyond that commit.

From the repository root, verify the archive before using it:

```bash
shasum -a 256 submissions/Closing_Auction_Final_Project.zip
```

Compare the result with `archive_manifest.json`. To inspect the deliverables without
adding another source tree to this repository, extract to a temporary directory:

```bash
python3 -m zipfile -e submissions/Closing_Auction_Final_Project.zip /tmp/auction-submission-review
```

The ZIP's root is `Closing_Auction_Final_Project/`; its original `README.txt` and
`03_project_code/START_HERE.md` explain the submission contents and reproduction
prerequisites.

The original packaging tools remain in `tools/`, with their historical audit records
in `final_checks/` and `verification.json`. They expect an expanded tree at
`submissions/final_project/`. If needed, extract the ZIP outside the repository and
copy its `Closing_Auction_Final_Project/` directory to that path. Rebuilding with
the original tools can overwrite the local submission ZIP, so preserve the frozen
archive separately before preparing another submission.
