# Threat model

Method: STRIDE, plus the privacy risks specific to anonymization. Assets, by order of
sensitivity: original media, hidden information, encryption key, accounts, anonymized media,
reports.

```mermaid
flowchart LR
    U[User or reviewer] -->|TLS| P[Proxy]
    P --> A[Application]
    A --> F[(Encrypted files)]
    A --> D[(Database)]
    A -->|private temporary folder| X[FFmpeg]
    K[Storage key] --> A
```

Trust boundaries: the network, the uploaded files, FFmpeg and the image decoders.

## STRIDE

| Threat | Example | Measures | Remaining risk |
|---|---|---|---|
| **S**poofing | Password guessing, stolen session | Argon2; 5 attempts per minute by address and by account; same answer for unknown accounts; random tokens stored hashed; HttpOnly, SameSite=Strict cookie | No second factor |
| **T**ampering | Modified stored file, modified weights | AES-GCM authenticates each chunk, its position and the file's identity; weights checked by SHA-256; signed images | An attacker with the key can rewrite files |
| **R**epudiation | "I never approved this file" | Audit trail with account, object and outcome; reviews recorded | The trail is in the same database: an administrator of the server can alter it |
| **I**nformation disclosure | Reading someone else's file | Access checked on each object; 404 for the jobs of others; administrators have no access to media; encryption at rest; `no-store` | A reviewer sees every result awaiting a review |
| **D**enial of service | Decompression bomb, huge video | Limits on size, pixels and duration checked before decoding; upload and request limits; one job at a time; pattern timeout | Limits are per process; one long video delays everyone |
| **E**levation of privilege | Malicious MP4 exploiting FFmpeg | Forced format, local files only, no shell; non-root, read-only container without capabilities | FFmpeg runs with the application's rights |

## Privacy risks

### P1. Missed faces, plates or texts

The most likely failure. Detection is measured below 100% (see the model cards), and lower for
small, blurred or hidden subjects.

*Measures:* low thresholds chosen for recall; safety margins; uncertain detections always shown;
second detection on the delivered file, with an independent model for faces; blocking until a
person decides; uncovered categories listed in each result.
*Remaining:* what no detector sees passes the validation. A human check is needed before any
publication.

### P2. Reversible blur

Blur and mosaic are computed from the original pixels, so they keep information. The experiments
in `mlops/privacy.py` measure recognition after each method, after reversal attempts, and for an
attacker who owns candidate pictures.

*Measures:* strength proportional to the region, with a floor that the policy cannot go below;
black boxes available for every category and by default for text.
*Remaining:* against an attacker who already has the original picture, **only the black box
protects**. Use it for any sensitive publication.

### P3. Metadata leakage

*Measures:* images are encoded again from pixels only, and checked; videos keep only image and
sound, without tags, chapters, subtitles or data tracks; output names are random identifiers.
*Remaining:* the sound is kept on purpose: **voices and spoken names are not anonymized**.

### P4. Re-identification through context

Clothes, tattoos, badges, places and companions can identify a person whose face is hidden. In
our test portrait, the name badge is too small for the OCR and stays readable to a person.

*Measures:* warning in each report; regions drawn by the reviewer.
*Remaining:* not automated. The result is "pseudonymized at best" rather than anonymous in the
sense of data protection law, unless a person confirms the context.

### P5. Sensitive information in logs and reports

*Measures:* file names are never read by the API nor logged; recognized text stays in memory and
only its kind is reported; errors give a type, not a message; tests search logs and reports for
the content of test files.
*Remaining:* positions of the hidden elements are in the reports, and the SHA-256 of the original
allows anyone who has that exact file to recognize its report.

## Deployment rules

1. Provide `ANON_STORAGE_KEY` from a secret manager. Without it, a key is generated next to the
   files, which only protects against a partial copy.
2. Serve over HTTPS with `ANON_COOKIE_SECURE=true`; see `compose.yaml`.
3. Encrypt the server's disk and swap: deleted files are unlinked, not overwritten.
4. Keep `ANON_STORE_ORIGINALS=false` unless reviewers need the originals.
5. Set `ANON_ALLOW_SELF_REVIEW=false` when a second person must approve.
