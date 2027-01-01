# Changelog

User-facing notes for releases.

---

## pymcap-cli 0.39.0, ros-parser 0.12.0

Headline: message paths support all of FoxQL, the syntax of Foxglove. This release also fixes lost messages
in `process --where` with several files, so please update if you use that.

### pymcap-cli 0.39.0

- `process --where` on several files no longer loses messages of other topics when the files list their
  topics in a different order.
- Message paths (`--query`, `--select`, `--where`, `plot`, `split`, `check`) now support all of
  [FoxQL](https://docs.foxglove.dev/docs/visualization/foxql), the syntax of Foxglove, as Digitalis does.
  For example, `cat --query 'speed=/odom.twist.twist.linear.x * 3.6'`.
- `process --where` and value rules of `check` also accept a condition without braces, such as
  `/odom.twist.twist.linear.x > 5`.
- Some existing paths give other results, see ros-parser below.

### ros-parser 0.12.0

- Message paths support everything in the FoxQL documentation: operators (`+`, `**`, `==`, `and`, ...),
  calls such as `.abs()`, `abs(...)`, and `hypot(...)`, casts, text and array functions, `null`, names in
  backticks, and expressions without a topic. Spellings like `.@abs` and `.@@delta` still work.
- These paths changed their result to match FoxQL:
  - `.@rpy` uses the order XYZ. The angles it gave before, as shown by ROS tools, are now `.@ypr`.
  - A filter only compares values of the same kind. Write `{is_active == true}` instead of `{is_active == 1}`.
  - `[:][0]` is the first value of each selected element, no longer the first selected element, which
    is `[0]`. `[2:2]` gives the value instead of a list with one value.
  - `.@round` rounds halves up, so `2.5` becomes `3`. `.@div(0)` is infinite, and `.@sqrt` and `.@log`
    give NaN outside their range, instead of an error.
- Functions of a list need no brackets after a slice: `/detections.objects[:]{score > 0.5}.length()` counts the
  matches, and `/detections.objects[:].score.max()` is the highest score.
- Filters can have functions and math, compare with the whole list, and test a field alone:
  `{pose.position.norm() < 20}`, `{score == score.max()}`, `{is_visible}`. In a comparison with another
  field a number is now always a number, as in `{4 <= y}`. Write a field that is named `4` in backticks there.
- A path that cannot be read raises `MessagePathSyntaxError`, which is both a `MessagePathError` and a `LarkError`.

## pymcap-cli 0.38.0, mcap-codec-support 0.21.0, mcap-ros2-support-fast 0.10.0, small-mcap 0.19.0, robo-ws-bridge 0.15.0, ros-parser 0.11.0, pointcloud2 0.9.0, pureini 0.12.0

Headline: `bridge serve` turns a folder into a catalog in Digitalis, with previews, GPS
tracks, image search, and access from your phone over Tailscale. Video work now uses ffmpeg or
GStreamer instead of PyAV, and point clouds use the Cloudini 1.6 library.

mcap-ros2-support-fast, ros-parser, and pointcloud2 have no changes for users.

### pymcap-cli 0.38.0

- `recover` now checks every chunk against its checksum. It copied a chunk with damaged content as it was and
  reported success, unless `--always-decode-chunk` was set. Such a chunk is now left out,
  and the exit code is `3`.
- `bridge serve` can find recordings by what their cameras show, such as "a bicycle", with the new
  `image-search` extra. It indexes the cameras in the background on the GPU or CPU, and answers at
  `/search?q=...` on the catalog's port. `--image-search cpu` leaves the GPU alone, `off` turns it off.
- Every command starts faster, because it no longer loads all the others. For example,
  `info` on a small file takes 0.3 instead of 0.7 seconds.
- Added `--cloudini-version` to `roscompress`, `process`, `bridge proxy`,
  `bridge play`, and `bridge serve`, and `cloudini-version` to
  `--pointcloud-topic-options`. `6` writes the newer Cloudini format, which made
  lossy clouds 8 to 38% smaller with zstd on our lidar test clouds, while
  encoding took up to 20% longer. Lossless clouds do not get smaller. The default
  stays `5`, because readers older than pymcap-cli 0.37, pureini 0.11, or the C++
  Cloudini library 1.4 reject V6.
- `bridge proxy` now prints a link for each of its addresses, such as the local
  network and Tailscale, that opens [Digitalis](https://digitalis.marko.im/)
  already connected. The link carries the self-signed certificate's hash, so
  there is nothing else to set up. On Linux it lists the address of every network
  interface except container bridges, also in `bridge serve`.
- With WebTransport running, `bridge proxy` now offers it to clients that connect to its
  `ws://` URL. [Digitalis](https://digitalis.marko.im/) switches over by itself, without
  losing or repeating messages, and stays on WebSocket where UDP is blocked. Other
  clients are not affected.
- `doctor` is about 2.5 times faster on chunked files: 6 instead of 15 seconds for a
  67 MB file with 200,000 messages.
- The status display of `bridge proxy`, `play`, `serve`, and `record` left a piece of
  itself behind whenever something was logged, for example when a client
  connected, and hid the log line. Log lines now appear above the display.
- That display is easier on slow connections. `bridge proxy` sends about a tenth of
  the bytes and nothing while the numbers stay the same, and a stalled SSH
  connection no longer stops the proxy from forwarding data.
- `bridge proxy` without the `webtransport` extra printed the command to install
  it without the extras' names.
- **Breaking:** the PyAV backend is gone, and with it `--backend pyav`,
  `--video-backend pyav`, `--mode pyav`, and `backend=pyav` in topic options. Use
  `auto`, `ffmpeg-cli`, or `gstreamer`. `video --mode` only takes `auto` and `ffmpeg-cli`,
  no longer `gstreamer`. Video work now always uses an `ffmpeg` or
  GStreamer you can choose yourself, including its hardware encoders. Without
  `ffmpeg` on `PATH`, the `video` extra downloads a portable one on first use, on
  Linux and macOS (x86_64, arm64) and Windows (x86_64); elsewhere, install `ffmpeg`.
  Without video hardware this takes up to about 50% longer than PyAV with ffmpeg 6,
  and is faster to about 35% slower with ffmpeg 9.
- `roscompress` of JPEG cameras no longer raises the contrast by about 3%, which
  the PyAV backend did.
- `rosdecompress --jpeg-quality` now takes effect with every backend. PyAV ignored
  it, so images are larger and better than before at the default of 90.
- `rosdecompress` and `bridge` keep the right timestamps when a recording starts
  between two keyframes or contains a damaged video packet, and report how many
  packets gave no image. With `ffmpeg-cli`, `rosdecompress` is also several times
  faster.
- `bridge proxy` with `ffmpeg-cli` sent every video frame several frames late and
  with the timestamp of a later one.
- `video` keeps the recorded time between frames with every encoder, and only
  picks hardware encoders that work on the machine. `--quality` and
  `--crf` now set a constant quality, except on VideoToolbox. PyAV turned them into
  a few fixed bitrates, the same one for all three `--quality` presets. MP4 files are
  much smaller with the presets, and larger with `--crf 18` or lower. It stops with an
  error when two images are more than a day apart.
- New installs no longer get Cyclopts 5, which we don't test with. It changed the exit
  code for wrong options from 1 to 2 on Python 3.11 and newer.
- `bridge serve` now opens the recordings in [Digitalis](https://digitalis.marko.im/)
  instead of the launcher page for Foxglove, which stays available at the printed address.
  The launcher still opens with a `--preset`, a message filter such as `--topic`, `--speed`,
  `--no-loop`, or a `--host` with one address other than localhost.
- `bridge serve` now indexes the recordings for the Digitalis catalog in a process of its own.
  It gives way to other programs and uses at most half of the cores, or `--index-cores`.
  New recordings are picked up within about a minute, a moved or copied one keeps its previews,
  and topics and times are there long before all previews are made. While 5,000 recordings are
  being indexed, the catalog loads in under a second instead of 10. `--db` chooses where the
  database and the preview images are.
- `bridge serve` and `pymcap-cli index` now share one database, so the first start indexes
  every recording again, and `index` commands may ask for `pymcap-cli index migrate`. The
  `bridge` extra includes `xxhash`. A database from a newer pymcap-cli is refused instead of
  being changed.
- `index scan` now records a file with a damaged summary as an error and continues, where some
  damage stopped the whole scan, and waits for another process that writes to the database.
  It also finds files that end in `.MCAP`.
- Opening the catalog's own address (`--port` + 1) in a browser leads to it in Digitalis. This
  also works through an HTTPS proxy such as `tailscale serve`, which other devices need.
- `bridge serve --tailscale` makes the catalog reachable over HTTPS from your phone and the other
  devices in your Tailscale network, but not from the internet, and prints a link and a QR code.
  It leaves everything else that Tailscale serves alone and ends together with the command.
- A link to a file that is not an `.mcap` no longer breaks the catalog of the whole folder.
- The Digitalis catalog of `bridge serve` now has previews and GPS tracks for ROS 1 and
  protobuf recordings, and previews of video (`CompressedVideo`) and raw images. Before, only
  JPEG or PNG images in ROS 2 and JSON recordings had them. Previews are also spread
  evenly over the recording. Video needs the `video` extra.
  Each recording is indexed once more after the update.
- The `catalog.json` of `bridge serve` is much smaller, so folders with tens of thousands of
  recordings work. For 5,000 recordings with two cameras it sends 1 MB instead of more than
  100 MB. Previews and topics in it need the current Digitalis web app, which loads the
  details of a recording when it is on screen.
- The Digitalis catalog of `bridge serve` now lists ROS 2 bags, which it left out. A bag that is
  split into several files is one recording, with one timeline, previews, and GPS track, and
  the current Digitalis web app opens all of its files together.
- ROS 2 bags with characters like `[1]` in their name are now read. Their split files were
  not found.
- Two files for the same split of a ROS 2 bag no longer break the list of recordings in
  `bridge serve`. They are listed one by one.
- `bridge serve` and `bridge play` now play recordings with protobuf, FlatBuffers, and Cap'n Proto
  topics. They failed with "Schema for topic ... is not UTF-8".
- `bridge record` stores binary schemas such as protobuf as they are. It stored the base64
  text that the server sends, which made those topics unreadable.
  `bridge serve` and `bridge play` still replay the old files.

### small-mcap 0.19.0

- `read_message` and `read_message_decoded` are now typed as generators, so type checkers accept
  `next()` and `.close()` on them.

### robo-ws-bridge 0.15.0

- Added `announce_webtransport` to the WebSocket server. It offers WebSocket clients to
  move their subscriptions to a WebTransport listener of the same endpoint.

### mcap-codec-support 0.21.0

- The `draco` extra needs DracoPy 2.0 or newer. With 1.7, compressing a point cloud
  silently dropped every field except the position, such as `intensity`.
- `CloudiniPointCloudCompressor` accepts `version=6` to write CloudINI V6.
- **Breaking:** removed `EncoderMode.PYAV`, the module
  `mcap_codec_support.video.pyav`, `video.common.get_encoder_options`, and the
  `AnyVideoBackend` protocol; use `VideoCompressionBackend`. The `video` extra
  installs `simplejpeg` (and NumPy) instead of `av`.
- **Breaking:** the ffmpeg backend of `create_video_compression_backend` returns
  complete JPEGs from `decode_image`, with `get_pix_fmt()` being `"mjpeg"`, instead
  of RGB pixels.
- `FFmpegVideoEncoder` and `create_encoder` accept `is_low_latency=True`, which
  returns each frame's packet right away where the encoder allows it, for live
  streams. SVT-AV1 stays a few frames behind.
- `VideoDecompressorProtocol` and `FFmpegVideoDecompressor` have a `close()` method that
  stops the decoder at once.
- `DecompressedFrame.skipped_packets` tells how many packets before a frame gave no
  image.
- Added `decode_video_keyframe`, which decodes a single keyframe to JPEG.
- `FFmpegVideoDecompressor` returns each frame with its own packet instead of
  several packets later, and follows changes of the resolution of H.264 and H.265.

### pureini 0.12.0

- The codec is now the C++ library Cloudini 1.6.0 instead of our own port of it,
  and the package has no Rust code any more. The Python API stays the same. On our
  lidar test clouds V6 encodes 1.4 to 3.1 times and decodes 1.1 to 1.6 times as
  fast. V5 decodes about as fast as before. It encodes 1.3 to 1.5 times as fast on
  the recorded clouds, but takes up to 1.6 times as long on a cloud with many
  integer fields. Dropping and sorting points takes 1 to 9 ms longer for clouds of
  131k to 500k points.
- Needs NumPy.
- Reads CloudINI V7, which Cloudini 1.6 writes with its lidar model.
- No longer writes CloudINI V2. Reading it still works.
- Lossy fields store NaN for values too large for the resolution. They were
  clamped to the largest number that fits. V6 keeps them as they are in the
  FLOAT32 fields of clouds that start with at least three of those.
- Extra bytes at the end of a chunk are ignored in lossless clouds and in V3 and
  V4.
- Encoding raises an error for field names that the header cannot hold: empty
  names and names with a `#`, a line break, or a space at either end. In existing
  clouds, a name is cut at a `#`, and an empty name can no longer be read.
- Runs on CPython only, not on PyPy.
- Clouds with a V2 header whose width is 10 more than a multiple of 256 can no
  longer be read.
- Linux wheels need glibc 2.28 instead of 2.17.
- Building from source needs a C++20 compiler and network access instead of Rust.

## pymcap-cli 0.37.0, mcap-codec-support 0.20.0, mcap-ros2-support-fast 0.9.0, small-mcap 0.18.0, robo-ws-bridge 0.14.0, ros-parser 0.10.0, pointcloud2 0.8.0, pureini 0.11.0

Headline: the live bridge can run over WebTransport, lossy point-cloud compression
keeps packed colors, CloudINI V6 clouds can be read and written, and many bugs
in reading, merging, and recovering recordings are fixed.

### pymcap-cli 0.37.0

- `bridge proxy` can also serve its downstream bridge over WebTransport (HTTP/3
  over QUIC), on the WebSocket port number over UDP. Each subscription has its
  own stream and small frames go first, so on a weak link images slow down
  instead of stalling every other topic. It is on by default once the new
  `webtransport` extra is installed, which needs Python 3.12 or newer on Linux
  (x86_64 or aarch64, glibc 2.34+) or macOS arm64. Without the extra, or when
  the UDP port cannot be opened, the proxy serves WebSocket only.
- Added `--no-webtransport`, `--webtransport-port`, `--webtransport-cert`, and
  `--webtransport-key` to `bridge proxy`. Without a certificate it keeps a
  self-signed one in the user cache directory and reuses it across restarts.
- `bridge proxy` prints a WebTransport URL that can be pasted straight into the
  Digitalis web app. It carries the certificate's SHA-256 as `#sha256=...` when
  browsers need it, which includes the default self-signed certificate. With a
  CA-issued certificate, replace the printed host with a name that the certificate
  covers.
- `bridge serve` now also serves a `catalog.json` for Digitalis on the next port
  (`--port` + 1), with ranged MCAP downloads, and prints a ready-to-open
  Digitalis link. Topics, GPS tracks, and camera previews are indexed in the
  background and cached. Previews need the `image` extra. The catalog and its
  downloads have no authentication, like the bridge itself.
- Deprecated the MCAP web inspector in favor of
  [Digitalis](https://digitalis.marko.im/). `info` no longer prints an inspector
  link by default, and `info --link` still works but logs a deprecation warning.
- `roscompress` and the live bridge keep packed point colors in lossy Cloudini
  output. See `mcap-codec-support` below for affected files.
- `recover-inplace` always rebuilds from the recording's data. It could truncate a
  readable chunked recording to nothing.
- `compress` and `decompress` with `--no-clobber` no longer delete the existing
  output file they refuse to overwrite.
- Merging recordings no longer drops topics when the inputs number their channels
  differently, or when a topic is excluded from one input and included from another.
  Topic renames are applied once per topic across all inputs.
- Unchunked output is no longer written with chunks copied from the input.
- Latching recognizes the numeric `durability: 1` that ROS 2 Humble and Iron record.
- `index` folder filters no longer match sibling folders that share a name prefix.
- Raw images with padded rows export without shearing, and geographic exports skip
  points without a finite position and leave out non-finite altitudes.
- `bridge proxy` resumes a topic that its source withdraws and advertises again, and
  follows topics by name when a restarted source assigns new channel IDs.
- `pymcap-cli` now requires `small-mcap` 0.18.0 or newer, its `bridge` extra
  `robo-ws-bridge` 0.14.0, and its `video` and `pointcloud` extras
  `mcap-codec-support` 0.20.0.

### mcap-codec-support 0.20.0

- Lossy Cloudini compression keeps packed point colors. `FLOAT32` fields named
  `rgb`, `rgba`, `bgr`, `bgra`, `argb`, or `abgr` hold color bits but were rounded
  like coordinates, which turned ordinary colors black. Files written in lossy mode
  by `mcap-codec-support` 0.2.0 to 0.19.0 (`pymcap-cli` 0.1.5 to 0.36.0) lost these
  colors permanently. `UINT32` colors, lossless mode, and Draco were not affected.
- Decompressed CloudINI point clouds take their size, layout, and byte order from the
  compressed data instead of the surrounding message.
- The FFmpeg decoder accepts raw VP9 and AV1 packets and codec names in any case.

### mcap-ros2-support-fast 0.9.0

- Fields after an empty list of messages now follow the standard CDR padding. Reading
  such data from ROS 2 could silently return wrong values. This affects an empty list
  of messages that contain 8-byte fields, followed by an 8-byte field such as
  `float64`. Messages with that layout written by earlier versions of this package do
  not decode correctly with this one and need to be re-encoded.
- One `DecoderFactory` can decode several recordings that use the same schema ID for
  different schemas.

### small-mcap 0.18.0

- `read_message` reads recordings whose summary leaves out channels or schemas,
  including in reverse.
- Rebuilding a summary finds channels and schemas that are defined only inside
  chunks, and indexes attachments and metadata from the data section.
- Copying chunks unchanged preserves records with trailing padding or non-ASCII
  compression names.

### robo-ws-bridge 0.14.0

- Added `WebTransportCertificate.needs_browser_pin`, which tells whether browsers
  should be given the certificate's hash to accept it.
- A new client no longer makes the server advertise all channels to every client
  again, which made them subscribe twice and receive duplicate messages.
- The client reconnects after the server closes the connection cleanly, and restores
  its subscriptions with the new channel IDs.
- `unadvertise` ends the subscriptions to the withdrawn channels and calls the
  `on_unsubscribe` handlers.

### ros-parser 0.10.0

- An escaped backslash in a message path string is no longer combined with the
  character after it, so `\\n` stays a backslash and an `n`.
- Message definitions with an empty last section or with comments before a `MSG:`
  header parse correctly.

### pointcloud2 0.8.0

- `read_points` with both `uvs` and `skip_nans=True` selects points by their position
  in the original cloud.

### pureini 0.11.0

- Reads CloudINI V6 clouds, the default format of the C++ library since 1.4.0.
  Lossy V6 clouds decode 1.1 to 1.7 times as fast as the same cloud in V5
  (Zstandard, 0.001 m resolution, four test clouds).
- Writes CloudINI V6 with `EncodingInfo(version=6)`. The output matches the C++
  library, is 8 to 38% smaller than V5, and takes no longer to write (same test
  clouds). V5 stays the default because older readers reject V6.
- Encodes integer fields faster: a cloud with five of them takes 20% less time
  in V5, with the same output.
- Binary headers decode for point clouds whose width has a low byte of 10, such as 10
  or 266 points.
- Encoding accepts 64-bit integer fields whose difference is only out of range across
  a chunk boundary, and extreme values in lossy streams that store raw integers.

### digitalis

- Removed the deprecated `digitalis` terminal app from this repository. 0.14.0 is
  its last release and stays available on PyPI. Use the
  [Digitalis web app](https://digitalis.marko.im/) instead.

---

## robo-ws-bridge 0.13.0

- Added the `webtransport` extra, which serves the Foxglove protocol over
  WebTransport through `WebTransportBridgeServer`. It shares channels and
  messages with a `WebSocketBridgeServer`, and gives each subscription its own
  QUIC stream so a large or lost frame delays only that subscription. The extra
  needs Python 3.12 or newer on Linux (x86_64 or aarch64, glibc 2.34+) or macOS
  arm64; the base package still installs everywhere.
- `WebSocketBridgeClient` connects over WebTransport for `https://` URLs, and
  `certificate_file` trusts a server's self-signed certificate.
- Queued frames that a newer one can replace no longer count toward the limit
  that disconnects slow clients, so large pending frames cannot trigger a reset
  on their own.
- The server rejects negative subscription IDs with an error status.

---

## pymcap-cli 0.36.0, mcap-codec-support 0.19.0, small-mcap 0.17.0, robo-ws-bridge 0.12.0, pointcloud2 0.7.0, digitalis 0.14.0

Headline: `roscompress` can be called from Python and returns its statistics and
dropped frames.

### pymcap-cli 0.36.0

- Added `compress()` in `pymcap_cli.cmd.roscompress_cmd`, which runs the
  single-file `roscompress` pipeline from Python. It returns processing
  statistics and every dropped image, raises `RoscompressError` on failure,
  never prompts, and rejects existing output unless `force=True`.
- `roscompress` reports a failure when processing had errors, even without
  `--delete-source`. The output is kept for inspection.
- `roscompress` leaves an existing output untouched when it fails before writing,
  and refuses an output that is a hard link to the input or to any split of an
  input bag.
- `file://` inputs with percent-encoded characters, Windows drive letters, or UNC
  hosts now open correctly, and `file://` bag directories expand to their splits.

### digitalis 0.14.0

- Fixed a crash in the diagnostics panel on Python 3.10 and 3.11 when it checked
  a message's status level.
- Removed the unused `lark` dependency.

### mcap-codec-support 0.19.0, small-mcap 0.17.0, robo-ws-bridge 0.12.0, pointcloud2 0.7.0

- Type annotation and internal cleanups only; no change in behavior.

---

## pymcap-cli 0.35.0, mcap-codec-support 0.18.0

Headline: video compression drops corrupt JPEGs without shifting the timestamps of
the frames around them, and works without a system FFmpeg.

### pymcap-cli 0.35.0

- `roscompress` skips malformed or incomplete JPEG images and logs each one with
  its topic, timestamps, frame ID, payload hash, and reason. The remaining frames
  keep their own timestamps.
- `roscompress` now fails and removes the partial output when an encoder loses
  frames or cannot flush, instead of writing a shorter video.
- The live bridge reports a failing video encoder or transform once per topic
  instead of on every frame.
- Fixed a failure when several processes cached the same ROS message package at
  once.
- The `video` and `pointcloud` extras now require `mcap-codec-support` 0.18.0 or
  newer.

### mcap-codec-support 0.18.0

- The `video` extra includes `portable-ffmpeg`, which downloads and caches FFmpeg
  on first use when `ffmpeg` or `ffprobe` is not on `PATH`.
- JPEG inputs are decoded independently with strict checks, and malformed ones
  raise the new `CorruptImageError`. The FFmpeg and GStreamer backends now need
  PyAV, included in the `video` extra, to validate JPEGs.
- Encoder flush failures and timeouts raise `VideoEncoderError` instead of
  silently losing frames.

---

## pymcap-cli 0.34.0

- Standardized worker configuration with documented `PYMCAP_` environment
  variables and matching command-line options. Compressed-output commands accept
  `--compression-workers`; `process` and `roscompress` accept
  `--video-decode-workers`. Legacy `MCAP_COMPRESS_WORKERS` and `VC_DECODE` remain
  supported with deprecation warnings, and explicit command-line values take
  precedence.
- Fixed Foxglove bridge seeking so reverse snapshot lookup does not block the
  WebSocket event loop and cancellation waits for in-flight transforms before
  closing their encoder, preventing seek-time FFmpeg broken-pipe races.

---

## pymcap-cli 0.33.0

- Added `hash`, which prints a stable, compression-independent structural
  fingerprint derived from schemas, channels, message counts, and every message
  log timestamp. Recordings whose messages live outside chunks are read directly,
  so chunked and unchunked rewrites of one recording hash identically. It is
  intentionally not a payload or byte-for-byte hash, and unreadable inputs are
  reported as errors instead of tracebacks.
- Simplified `roscompress --batch` validation and resume handling. Batch jobs now
  use unique adjacent partials, require readable outputs with per-topic message
  counts, and compare preserved-topic counts whenever the source provides them.
  Resume records use the recipe, source size and modification time, and output
  size, followed by the same lightweight output validation. A source that is not
  a readable MCAP file fails its job instead of committing an empty output.
- `info` no longer crashes on a recording whose messages share a single
  timestamp; the throughput rate is omitted when the duration is zero.
- Removed the `batch` extra and its hashing dependency; batch mode is available
  from the base package. Existing legacy batch archive records are not supported.
- Local input dispatch now rejects unsupported URL schemes explicitly while
  continuing to treat Windows drive paths as local files.

---

## pymcap-cli 0.32.0, small-mcap 0.16.0

Headline: recording reliability workflows gain bounded structural reports,
cross-topic pipeline contracts, transactional directory compression, paired
event windows, and safe non-blocking following of growing MCAP files.

### pymcap-cli 0.32.0

- `doctor --format jsonl` emits schema-backed machine-readable findings and a
  final summary while retaining only bounded finding samples. Doctor also
  streams large attachments and private records and replays compact validation
  state from a temporary file instead of retaining the whole recording in
  memory.
- Version 2 `check` specifications can select log, publish, or decoded-message
  clocks and validate cross-topic pipeline cardinality and latency with explicit
  lateness, pending-message, and recording-boundary grace limits.
- `roscompress --batch --output-dir ...` recursively processes recordings as
  independent adjacent-partial transactions. Outputs are structurally
  validated, fsynced, atomically published per file, and authenticated for
  resume with the recipe, source fingerprint, and full output SHA-256.
- `split --window-start ... --window-end ...` discovers paired MessagePath
  boundaries before writing, applies explicit malformed-window policies, and
  publishes only after every staged output validates and the source is proven
  unchanged.
- File and live `cat` now share one encapsulated query runtime for independent
  stream state, projections, and terminal reducer naming.

### small-mcap 0.16.0

- Added `McapFollower`, a bounded non-blocking reader for append-only local MCAP
  files. It preserves partial records across polls, emits complete chunks
  without waiting for indexes, optionally validates CRCs, and raises explicit
  errors when the followed file is truncated or replaced.

---

## pymcap-cli 0.31.0

Headline: indexed recording workflows gain per-file MessagePath statistics and
substantially faster scans, while ROS compression profiles and source cleanup
become safer and more explicit.

- Added `index stats` to run terminal MessagePath reducers such as `@@max`,
  `@@mean`, and `@@count` once per indexed file, with table and JSON output,
  folder filtering, variables, and clear stale-file errors.
- Accelerated fresh, incremental, and unchanged index scans by avoiding
  unnecessary process pools and catalog-wide cache loads. Directory discovery
  stays serial on fast local storage and switches to bounded threaded walking
  when initial directory reads indicate a slow mount.
- Per-topic `roscompress` profiles now use validated typed options. Profiles can
  use `mode=keep` to copy matching video or point-cloud topics unchanged, or
  `mode=default` to reset earlier overrides for the same selector.
- `roscompress` and `rosdecompress` now support `--delete-source`. They preserve
  the input when processing reports errors, output validation fails, or an
  unfiltered transform writes fewer messages than the source.

---

## pymcap-cli 0.30.0

- Fixed the isolated `pointcloud` extra so the `pymcap-cli` entry point no
  longer imports the optional live-bridge dependency.
- Extended the built-wheel dependency matrix to run the CLI with the
  `pointcloud` extra in isolation.

---

## pymcap-cli 0.29.0, mcap-codec-support 0.17.0

Headline: `roscompress` can tune video and point-cloud compression per topic,
while codec decoders now return ROS-like messages that compose directly with
the rest of the ROS tooling.

### pymcap-cli 0.29.0

- `roscompress` accepts repeatable per-topic video and point-cloud profiles.
  Selectors are case-insensitive full-match regexes, unspecified values inherit
  the global settings, the first matching profile wins, and unmatched or fully
  shadowed profiles produce a warning.
- Video profiles can override quality, codec, encoder, scale, and backend;
  point-cloud profiles can override resolution, format, schema, encoding,
  compression, and Draco compression level.
- The FFmpeg CLI backend accepts global and per-topic output arguments using
  shell-style quoting without invoking a shell. Per-topic arguments can extend
  or clear the inherited global arguments.
- Decompression and PCD export consume the codec library's ROS-like image and
  point-cloud messages directly, keeping attribute access and CDR re-encoding
  consistent with ordinary decoded ROS messages.

### mcap-codec-support 0.17.0

- Video and point-cloud decoder factories return exported ROS-like `Image`,
  `CompressedImage`, `PointCloud2`, and `PointField` dataclass instances instead
  of dictionaries. They expose standard message metadata and field access and
  work directly with existing point-cloud helpers.
- Video compression backends support explicit extra encoder arguments for the
  FFmpeg CLI path and reject them clearly for PyAV and GStreamer instead of
  silently ignoring unsupported settings.

---

## pymcap-cli 0.28.0, mcap-codec-support 0.16.0, mcap-ros2-support-fast 0.8.0, pointcloud2 0.6.0, pureini 0.10.0, small-mcap 0.15.0, robo-ws-bridge 0.11.0, ros-parser 0.9.0, digitalis 0.13.0

Headline: ROS message tooling gains RIHS01 hashing, definition search, and
compact output, while CDR, point-cloud, video, and MCAP edge cases are hardened
for interoperable and damaged-data workflows.

### pymcap-cli 0.28.0

- New `msg hash` resolves a ROS 2 message and prints its RIHS01 interface hash.
- New `msg search` finds message types and fields in explicit paths,
  `AMENT_PREFIX_PATH`, and the local cache, with opt-in `--remote` distro-wide
  search and optional definition output.
- `msg def` can print only the root definition and compact it by removing
  comments, constants, and blank lines. The message browser now reports an
  unavailable distro archive as a service error instead of rendering it as an
  empty package.

### mcap-codec-support 0.16.0

- HEVC NVENC uses the validated p5/HQ constant-QP mapping and keeps supported
  MJPEG-to-HEVC conversion on CUDA, including range conversion, without changing
  H.264 behavior.
- Video encoders preserve padded ROS image rows across FFmpeg, GStreamer, and
  PyAV backends instead of treating row padding as pixel data.

### mcap-ros2-support-fast 0.8.0

- CDR encapsulation is now legal and byte-compatible with rosbags in both byte
  orders. Big-endian payloads decode correctly, PL_CDR is rejected explicitly,
  ROS `char` maps to `uint8`, and zero-length sequences no longer gain padding
  that the decoder would skip.

### pointcloud2 0.6.0

- Organized clouds preserve their axes and `row_step` padding, subarray dtypes
  round-trip through field definitions, and one-shot field iterables are handled
  consistently.

### small-mcap 0.15.0

- Readers validate attachment CRCs and chunk record envelopes, including all
  chunk decode paths, and non-seekable reads retain log-time order through the
  final chunk.
- Rebuilding a file truncated inside chunk data now rolls the incomplete chunk
  back instead of publishing indexes beyond end-of-file. Chunked writes also
  validate channel IDs and writer state.

### ros-parser 0.9.0

- String unescaping preserves escaped backslashes, boolean defaults are
  case-insensitive, and integer bounds are enforced from one consistent range
  table.

### pureini 0.10.0

- Removed unnecessary unsafe integer stores while preserving the encoded format
  and codec behavior.

---

## pymcap-cli 0.27.0, mcap-codec-support 0.15.0, pureini 0.9.0

Headline: Rust CloudINI compression reached 92.8× real time for 1 cm lossy
point clouds on a representative 6 GiB recording, while new live bridge
monitors make field diagnostics easier.

### pymcap-cli 0.27.0

- Added `bridge hz`, `bridge bw`, and `bridge stats` for continuous,
  scrollback-friendly topic rate, bandwidth, and delay monitoring.
- `bridge serve` now shows cached indexed recording metadata without scanning
  payloads, uses port 8766 by default, and offers codec transforms through the
  composable `bridge-codecs` extra.
- Point-cloud cleanup and compression are fused through the Rust backend, with
  correct big-endian, organized-row, and multi-value field handling. PCD and raw
  video export also honor row strides.
- Removed the built-in Parquet exporter and Datasette browser. Ordinary video
  and point-cloud workflows no longer require NumPy.

### mcap-codec-support 0.15.0

- CloudINI compression now performs invalid-point filtering and stable grouping
  natively while preserving organized layouts and returning updated dimensions.
- Video encoding supports legacy Jetson FFmpeg and GStreamer stacks.

### pureini 0.9.0

- Replaced the Python/Numba codec with a Rust/PyO3 extension that has no Python
  runtime dependencies, preserves CloudINI V2-V5 compatibility, defaults to
  V5, and ships stable-ABI wheels for major desktop and Linux platforms.
- Native validation now rejects malformed data deterministically instead of
  producing invalid output or panicking.

---

## pymcap-cli 0.26.0, mcap-codec-support 0.14.0, small-mcap 0.14.0, robo-ws-bridge 0.10.0, digitalis 0.12.0, mcap-ros2-support-fast 0.7.0, pureini 0.8.0

Headline: decoded MessagePath predicates can filter recording contents,
`cat` can combine multiple projections from one topic, and bridge playback
recovers cleanly from speed changes and rejected connections.

### pymcap-cli 0.26.0

- `process --where` filters decoded ROS 2 CDR and JSON messages with
  topic-qualified MessagePath predicates. Repeated predicates for a topic are
  ORed, `&&` combines conditions within one predicate, and `--var` values are
  available to comparisons; topics without a predicate pass through unchanged.
- `cat` and `bridge cat` accept multiple `--query` projections for the same
  topic and combine them into one object per source message. Optional
  `LABEL=/topic.path` names make projected output stable and readable, including
  for stream transforms and reducers.
- Grouped terminal projections retain schema-aware enum labels and ROS time
  rendering instead of falling back to raw values.
- Missing inputs now produce a concise `File not found` diagnostic instead of a
  traceback and suggest the matching `.mcap` path when one exists.
- Changing Foxglove playback speed restarts from the active playhead and reports
  the resumed session as playing, avoiding jumps and stale buffering state.

### mcap-codec-support 0.14.0

- FFmpeg hardware-encoder probes use hardware-safe frame dimensions, so encoders
  that reject 64×64 inputs are no longer incorrectly treated as unavailable.
- Removed unused point-cloud compatibility aliases, specialized decoder
  factories, and the PyAV `JpegEncoder`; use the unified compressed-point-cloud
  decoder and the current Cloudini or Draco compressor classes.

### small-mcap 0.14.0

- The base package no longer has a runtime dependency on `typing-extensions`.

### robo-ws-bridge 0.10.0

- WebSocket clients treat close code 1008 (policy violation) as a terminal
  server rejection and surface its reason instead of reconnecting forever.
- Removed the unused soft-limit congestion API from `ConnectionOutbox` and
  `WebSocketBridgeEndpoint`; hard outbox limits and delivery policies remain.

### digitalis 0.12.0

- Removed unused placeholder, timing, and exception helpers.
  `InvalidFileFormatError` now derives directly from `Exception`.

### mcap-ros2-support-fast 0.7.0

- Removed unused generated-code comment switches and `CodeWriter` helpers; ROS 2
  encoder and decoder behavior is unchanged.

### pureini 0.8.0

- Removed unused allocating varint and integer-conversion helpers plus
  `sizeof_field_type`; the buffer-based encoding APIs remain.

---

## pymcap-cli 0.25.0, mcap-codec-support 0.13.0, small-mcap 0.13.0, robo-ws-bridge 0.9.0

Headline: `bridge serve` playback is now controlled directly from Foxglove,
with shareable per-connection URLs, responsive seeks, reusable MCAP caches, and
graceful playback of incomplete recordings.

### pymcap-cli 0.25.0

- `bridge serve` now uses Foxglove's native play/pause, seek, and playback-speed
  controls. Every connection gets an independent playhead and cache, playback
  state stays synchronized after seeks and reconnects, and closing Foxglove
  releases that session.
- Launcher links are shareable Foxglove connection URLs. They preserve ordered
  multi-file selections and can select `none`, `compress`, `fast`, `low`, or
  `decompress` transforms per connection without changing server defaults.
- Seeks publish the requested state immediately and reuse open files, summaries,
  and recently decompressed chunks instead of reopening and re-decoding the
  recording on every jump.
- Incomplete recordings can be played without modifying the source. The server
  reconstructs available indexes in memory, ignores only a truncated tail, and
  reports recovery, playback failures, and dropped-frame degradation in
  Foxglove's Problems panel.

### mcap-codec-support 0.13.0

- Live JPEG-to-video transforms begin emitting frames after a minimal FFmpeg
  probe instead of waiting for the default probe window, reducing startup
  latency for Foxglove video playback.

### small-mcap 0.13.0

- New `McapFile` keeps one recording open across independent forward and reverse
  iterators and caches its summary and recently decompressed chunks, making
  repeated seeks substantially cheaper.
- Opt-in incomplete-file recovery reconstructs indexes in memory, validates
  recovered data, preserves complete on-disk message indexes, and leaves the
  source untouched.

### robo-ws-bridge 0.9.0

- Servers can expose Foxglove-native playback control, including time ranges,
  play/pause, seeks, speed changes, and synchronized playback state.
- Session IDs and lifecycle-aware status messages let clients clear stale
  visualization state and show or remove actionable items in Foxglove's
  Problems panel.

---

## pymcap-cli 0.24.0, small-mcap 0.12.0, robo-ws-bridge 0.8.0

Headline: new lossless `add`, `sort`, and `decompress` commands complete
Foxglove `mcap` parity, `filter` now keeps attachments and metadata by default,
bridge streaming shares one adaptive video-quality policy across `serve` and
`proxy` and degrades gracefully on slow or headless links, and multi-input
merges re-encode chunks in parallel across cores.

### pymcap-cli 0.24.0

- New `add` attaches an attachment or metadata record to a recording as a
  lossless copy-and-append, `sort` rewrites a recording with its messages
  reordered by a stable sort, and `decompress` writes an uncompressed copy.
  With these the CLI covers the full set of Foxglove `mcap` utility commands.
- `filter` now includes attachments and metadata by default (previously
  excluded), adds `--exclude-attachments` and `--exclude-metadata`, and gains
  the lossless-rewrite knobs `--order`, `--no-chunks`, and `--no-crc`.
- `recover`'s exit code now reflects how much was salvaged: `0` for a full
  recovery, `3` when output was produced but the input was truncated or corrupt
  so data was lost, and `1` when nothing was recoverable. Recovery behavior,
  `--delete-source` guards, and output are otherwise unchanged.
- `bridge serve` and `bridge proxy` share a single transport-agnostic adaptive
  video-quality policy. Under congestion, video steps down — capping the frame
  rate first, then rebuilding the encoder at a lower resolution with a fresh
  keyframe. `--adaptive-quality` is on by default for `--image-format video`.
  Proxy downstream sends now route through the bridge outbox with per-schema
  delivery (encoded video reliable, standalone frames latest); the obsolete
  `--send-queue-size` is removed.
- `bridge serve`: a bare `--host` binds all interfaces and advertises every
  reachable URL (localhost, LAN, Tailscale/CGNAT), Vite-style, while a single
  host value and the `127.0.0.1` default are preserved. Video restarts with a
  keyframe at each loop and seek boundary so Foxglove no longer shows a red
  cross on repeat. The library UI launches Foxglove in one click and links
  active sessions straight to the in-page controller, which gains 1x/5x/10x
  speed presets. Ctrl+C shuts down cleanly.
- `bridge serve` stays quiet on headless hosts: it skips the automatic browser
  launch when there is no graphical session, instead of falling back to a
  terminal browser that hijacks the terminal and cannot open `foxglove://`
  links.
- Cross-argument CLI constraints are enforced at parse time through cyclopts
  validators, so invalid flag combinations fail consistently instead of
  erroring inconsistently or being silently ignored. `--help` is unchanged.
- Multi-input merges re-encode remapped chunks whole on worker processes
  instead of the serial per-message path, and the in-flight worker pool scales
  to available cores. Merge and recover throughput improve accordingly and the
  output remains an exact multiset of the inputs.

### small-mcap 0.12.0

- The chunk re-encoder accepts an input→output channel remap (from
  `Remapper.channel_id_map`), so a merge's remapped chunks can be re-serialized
  whole on a worker rather than message by message.

### robo-ws-bridge 0.8.0

- Playback delivery adapts to slow links: the server drops stale inputs and
  paces sends so a congested connection degrades gracefully instead of building
  an unbounded backlog.

---

## pymcap-cli 0.23.0, digitalis 0.11.0, robo-ws-bridge 0.7.0, ros-parser 0.8.0

Headline: MCAP validation becomes spec-driven and works against both recordings
and live bridges, recording libraries open directly in Foxglove with shared
playback controls, and MessagePath gains stateful cross-message transforms and
reducers.

### pymcap-cli 0.23.0

- New `check` validates recordings against a YAML specification covering
  required topics, message counts, schemas, frequency windows, and MessagePath
  value rules. `bridge check` applies the same rules to live Foxglove WebSocket
  connections and can additionally validate publishers, subscribers, and
  connection-graph nodes.
- Checks correctly handle summary-less and torn recordings: frequency maxima
  include the final complete window, and rules that require an unknown
  `$recording_end_ns` now report an explicit evaluation error. Offline and live
  checks share their message-rule evaluator and channel decoder cache, including
  negative caching for malformed schemas.
- `bridge serve DIRECTORY` provides a minimal recursive recording browser.
  Selecting one or more MCAPs opens Foxglove Desktop through
  `foxglove://open`; repeated `file` query parameters merge recordings by log
  time. Matching clients share play/pause, seek, speed, and loop controls.
- Directory playback does no transform or playback work without subscribers,
  releases unused codec state, and removes idle sessions after the final
  listener disconnects. At speeds the encoder or connection cannot sustain,
  stale inputs are dropped before further transform work instead of building a
  backlog; the UI reports the dropped-message count.
- Global `--debug-io` reports read and seek calls plus bytes read for every
  opened input, with per-file labels for multi-input commands.
- `cat`, bridge streaming, plots, derived exports, and expression splits use the
  stateful MessagePath evaluator and support the new `@@` stream operations.
- `tftree` scans messages concurrently and throttles terminal refreshes while
  still rendering topology changes immediately.
- Commands that write MCAP output now fail before processing with a concise
  error when the destination directory does not exist; `recover` no longer
  exposes the underlying `FileNotFoundError` traceback.

### digitalis 0.11.0

- Plot panels use `ros-parser`'s shared `MessagePathEvaluator` instead of a
  separate transform implementation. Cross-message plot transforms now use the
  `@@` syntax, such as `@@delta`.
- Plot-path validation catches incomplete and invalid modifier pipelines while
  editing instead of crashing the Textual input handler. Stream reducers such
  as `@@max` are rejected with a clear explanation because they do not produce
  a plot series.

### robo-ws-bridge 0.7.0

- New `WebSocketBridgeEndpoint` separates Foxglove protocol state and connected
  clients from the TCP listener. Applications can attach multiple routed
  WebSocket sessions to independent endpoints, while `WebSocketBridgeServer`
  remains the listener-owning convenience API.

### ros-parser 0.8.0

- Breaking: cross-message transforms move from single-`@` modifiers to dedicated
  `@@` segments. `@@delta`, `@@derivative`, `@@timedelta`, and
  `@@unchanged_for` run through the new stateful `MessagePathEvaluator`.
  Removed legacy spellings fail with a migration hint.
- Constant-memory stream reducers add `@@count`, `@@min`, `@@max`, `@@mean`,
  `@@sum`, `@@rms`, `@@first`, and `@@last`. Object arithmetic modifiers can
  aggregate selected fields within one message.
- Unknown `@` and `@@` modifier names fail during parsing rather than the first
  evaluation. Stream state re-baselines after backward timestamps such as a
  playback seek, and derivatives skip equal-timestamp samples.

### Workspace

- Package bump detection now includes package metadata changes, so release
  automation does not miss dependency or packaging-only updates.
- Pre-commit's fast-test workflow skips generated-schema churn and benchmark
  suites while retaining package-level coverage.

---

## pymcap-cli 0.22.0, mcap-codec-support 0.12.0

Headline: Base installs and lightweight commands no longer pull in optional
codec, numeric, bridge, or compression stacks, and CI now verifies every extra
from built wheels.

### pymcap-cli 0.22.0

- The base package and `compress` command no longer import NumPy,
  `mcap-codec-support`, or bridge dependencies. Media and bridge modules load
  only when their corresponding commands are used.
- `index serve` reuses the existing `xxhash` extra instead of duplicating its
  version constraint, and missing-extra guidance now shows complete `uvx`
  commands.
- Built-wheel checks cover the base install, every individual extra, and the
  aggregate `lite` and `all` installs.

### mcap-codec-support 0.12.0

- Importing the package no longer eagerly imports optional video, point-cloud,
  NumPy, or ROS2 dependencies. `create_decoder_factories()` loads them only
  when the factory is called.
- The `video` extra now includes the ROS2 decoder it uses, and built-wheel
  checks verify the base package and every codec extra independently.

### Workspace

- Import-linter now enforces ownership of codec, numeric, media, export, hash,
  compression, and bridge dependencies.
- The deprecated `websocket-proxy` package was removed from the workspace,
  lockfile, documentation, and publishing workflow.

---

## pymcap-cli 0.21.0, mcap-codec-support 0.11.0, mcap-ros2-support-fast 0.6.0, ros-parser 0.7.0, small-mcap 0.11.0, robo-ws-bridge 0.6.0

Headline: MCAP inspection and transformation gain one shared filtering and
MessagePath interface, richer plots and value-aware splitting, ROS2 QoS
rewrites, and direct bridge playback with subscriber-aware just-in-time media
transforms.

### pymcap-cli 0.21.0

- Breaking: file-reading commands now use one message-filter convention. Use
  repeatable `-t/--topic` and `-x/--exclude-topic` for full-match regexes;
  ordinary ROS topic names naturally match exactly. Time windows consistently use
  inclusive `-S/--start` and exclusive `-E/--end`, accepting nanoseconds,
  unit-suffixed absolute values, RFC3339, or recording-relative values such as
  `+10s`, `-30s`, `@10s`, and `end-30s`. The old
  `--topics`, `--exclude-topics`, separate regex/glob flags, `--start-secs`,
  `--end-secs`, `--start-nsecs`, and `--end-nsecs` aliases were removed.
- New `bridge play` chronologically merges recordings into an existing Foxglove
  bridge, while `bridge serve` hosts recordings directly. Both can apply
  `roscompress` or `rosdecompress` just in time; serving transforms only topics
  with active subscribers, and playback can opt into the same behavior.
- MessagePath variables from repeatable `--var NAME=VALUE` options or
  `PYMCAP_VAR_*` environment variables work across querying, exports, plots,
  processing, splitting, and bridge commands. `cat --query` is repeatable, and
  structured exports can select multiple named derived columns.
- `split` and `process` can start segments when a MessagePath expression changes
  value, with typed values available in output filenames plus options for
  hysteresis, skipped values, and trailing context.
- `plot` adds XY trajectories, numeric histograms, and categorical frequency
  bars alongside time series. Paired XY samples remain aligned during LTTB
  downsampling.
- `process` can apply exact-topic YAML and regex-based QoS overrides, then
  optionally rewrite ROS2 QoS policy names to Humble-compatible numeric values.
- `bridge info` now lists advertised ROS services as well as channels.
- Interrupting video compression now aborts active processor backends and keeps
  progress and error output on the correct terminal stream.

### mcap-codec-support 0.11.0

- Video decoding now covers H.264, H.265, VP9, and AV1 with working decoder
  fallbacks. Multi-frame JPEG output uses monotonic timestamps and safely
  recreates its encoder when frame dimensions change.
- `create_decoder_factories()` provides the correctly ordered video,
  point-cloud, and general ROS2 decoder stack for `small-mcap` readers.
- AV1 software encoding falls back to SVT-AV1 when libaom is unavailable.

### mcap-ros2-support-fast 0.6.0

- Fix CDR alignment after empty primitive sequences, including nested
  `ParameterEvent` messages found in real recordings.
- Decoded ROS2 messages expose schema constants as read-only class and instance
  attributes, matching standard generated ROS2 Python messages.

### ros-parser 0.7.0

- MessagePath filters short-circuit rejected values, resolve ROS enum names from
  message constants, and support current-value comparisons and membership such
  as `{>=-40}` and `{in [1, 3, $selected]}`.
- Array reducers add `.@min`, `.@max`, `.@sum`, `.@mean`, and `.@rms`;
  `.@length` reports sequence size, and `.@norm` accepts numeric arrays and
  vector objects with `x`, `y`, and optional `z` fields.
- Breaking: `.@quat` now requires Foxglove-compatible `roll`, `pitch`, and `yaw`
  input fields instead of treating `x`, `y`, and `z` as Euler angles.

### small-mcap 0.11.0

- Decoded reads pass chunk-backed memoryviews directly to compatible decoder
  factories instead of copying every message payload to `bytes`.

### robo-ws-bridge 0.6.0

- Servers can broadcast playback clock updates to connected clients, enabling
  `pymcap-cli bridge serve` to publish recording time during playback.

---

## pymcap-cli 0.20.0, mcap-codec-support 0.10.0, pureini 0.7.0

Headline: filtered MCAP reads skip work at every level, `roscompress` produces
time-local non-overlapping chunks, and media transforms make better use of
hardware and CPU parallelism. Point-cloud cleanup is substantially faster and
is now available in the live bridge proxy; automatic sorting by lidar ring is
removed in favor of explicit `--pointcloud-sort-field line`.

### pymcap-cli 0.20.0

- `filter --early-bail` stops scanning at the first message at or after `--end`
  when an unindexed input is ordered by `log_time`. This is opt-in because later
  out-of-order messages would be ignored.
- Time and topic filters can reject unchunked messages from their fixed headers
  and seek past the payload instead of reading it. Indexed inputs preselect the
  surviving chunks from the summary and seek directly to them; lazy chunk reads
  and decoding are also dispatched concurrently where positional I/O is
  available.
- Fix: `roscompress` no longer combines delayed outputs from different video or
  point-cloud topics into wide, heavily overlapping chunks. Already-compressed
  schemas are grouped per topic, and their chunks are capped at a 10-second log
  time span for predictable seeking.
- `roscompress` uses larger input buffers, asynchronous output writes, and a
  dedicated point-cloud worker pool even when video compression is also active,
  allowing point-cloud work to overlap the read, video, and write pipeline.
- `bridge proxy` gains `--pointcloud-drop-invalid`,
  `--no-pointcloud-drop-invalid`, and `--pointcloud-sort-field`, applying the
  same cleanup pipeline used by offline compression. Live point-cloud transforms
  run across multiple workers while stale out-of-order completions are dropped.
- Point-cloud cleanup no longer sorts by the `line` field automatically. Invalid
  points are still dropped by default when point-cloud compression is enabled;
  pass `--pointcloud-sort-field line` to group lidar rings explicitly.
- Video backend selection probes the Jetson GStreamer hardware JPEG pipeline in
  `auto` mode and uses it when healthy. On high-core systems, `auto` prefers a
  hardware ffmpeg subprocess over hardware PyAV so independent camera encoders
  can run outside the GIL. Explicit encoder selection now searches all backends.

### mcap-codec-support 0.10.0

- Point-cloud preprocessing adds fast raw-buffer paths for removing invalid
  points and stable-grouping small discrete fields such as lidar ring. Numba
  kernels copy complete points and use counting sort where the layout permits,
  with the structured-array implementation retained as a fallback.
- Video backends expose whether decode prefetch is useful, allowing the batch
  pipeline to avoid redundant decode pools for subprocess and GStreamer paths.
  GStreamer uses a smaller in-flight queue and a timed hardware liveness probe.
- The `video` extra installs NVIDIA's nvJPEG Python package on ARM64 Linux for
  Jetson hardware JPEG decoding.

### pureini 0.7.0

- Point-cloud encoding accepts general readable buffers and builds compressed
  output from exact-size parts instead of allocating a conservative worst-case
  buffer, reducing allocation and copying overhead.

---

## pymcap-cli 0.19.0, mcap-codec-support 0.9.0

Headline: media compression becomes a first-class part of the processing
pipeline. `roscompress` / `rosdecompress` are rebuilt on the processor chain
(so they compose with topic filtering, splitting, and rechunking), `process`
gains one-stop `--compress-video` / `--compress-pointcloud`, and a new
`bridge proxy` brings the same transcoding live in front of a Foxglove bridge.
Video encoding grows hardware backends (NVENC, Jetson GStreamer, hardware JPEG
decode) and two new codecs (VP9, AV1).

### pymcap-cli 0.19.0

- `bridge proxy` (new) — a low-latency transforming proxy in front of a live
  Foxglove WebSocket bridge. Converts `sensor_msgs/Image` /
  `sensor_msgs/CompressedImage` to `foxglove_msgs/CompressedVideo` and
  `PointCloud2` to compressed point clouds just-in-time, with per-topic
  throttling, latest-only forwarding, and keyframe-aware dropping so a dropped
  video packet never leaves the client stuck on a corrupt frame. Optional live
  terminal dashboard (`--dashboard`, default on). Reuses the same processor
  transcoders as the offline commands, superseding the standalone
  `websocket-proxy`.
- `bridge delay` (new) — measure a live bridge's clock offset and report each
  topic's ROS header age, to spot lagging or stale publishers.
- `process` gains `--compress-video` and `--compress-pointcloud` — run the image
  and point-cloud transcodes inline in the general one-stop command, composed
  with topic drop, time filter, split, and rechunking.
- `roscompress` / `rosdecompress` are reimplemented on the processing pipeline,
  so compression now composes with topic filtering, splitting, and rechunking in
  a single pass instead of a standalone step.
- Video compression adds the **VP9** and **AV1** codecs (`--codec vp9|av1` on
  `roscompress`, `--video-codec` on `process`, `--image-codec` on
  `bridge proxy`) alongside H.264/H.265.
- `roscompress` can emit **PNG** `CompressedImage` (`--image-format png`) in
  addition to JPEG and video.
- Video transcoding runs a two-stage decode/encode pipeline — a shared decode
  pool feeds one encoder thread per camera topic — so independent cameras encode
  concurrently and decode overlaps encode, beating the standalone converter.

### mcap-codec-support 0.9.0

- Video compression backends for image→`CompressedVideo` transcoding: in-process
  PyAV, an ffmpeg-CLI subprocess backend with portable NVENC selection, and an
  opt-in Jetson (L4T `nv*`) GStreamer backend with hardware JPEG decode offload.
  `auto` prefers the fastest working backend.
- New codecs: **VP9** and **AV1** end-to-end — encode (ffmpeg muxes them into
  IVF, split back into per-frame packets) and decode.
- PNG image compression alongside JPEG.
- Hardware JPEG-decode offload where available, so camera transcodes don't
  bottleneck on CPU JPEG decoding.
- One shared `VideoEncoderSession` (adaptive geometry + hardware→software
  fallback) drives both the batch pipeline and the live `bridge proxy`, and the
  video backends accept any structural image message (`DecodableImageMessage`),
  not just `small_mcap`'s `DecodedMessage`.

---

## pymcap-cli 0.18.0, mcap-codec-support 0.8.0, pureini 0.6.0

Headline: `roscompress` reaches ~parity with a plain `compress` — point clouds
now encode in true parallel (the JIT codec releases the GIL) and the ffmpeg
video path no longer serializes feeding against the encoder.

### pymcap-cli 0.18.0

- `roscompress` point-cloud encoding scales across cores instead of plateauing
  at ~2-3x: with the codec releasing the GIL, the worker pool (capped at 4, the
  measured knee) encodes clouds genuinely in parallel, bringing `roscompress` to
  roughly the speed of a plain `compress`.
- `roscompress` video is ~1.75x faster on a multi-camera file — feeding frames
  to ffmpeg no longer blocks on the encoder's output.

### mcap-codec-support 0.8.0

- ffmpeg-CLI video encoder: feeding a frame no longer blocks up to 0.2s on the
  encoder's output, and the reader thread blocks on `os.read` instead of
  spinning.
- Fix: the Annex-B splitter now recognizes both 3- and 4-byte start codes and
  access-unit-opening NAL rules, so an SPS-led IDR frame is no longer merged into
  the previous frame — previously one frame per GOP was lost.

### pureini 0.6.0

- `encode_chunk_jit` releases the GIL, so point-cloud compression parallelizes
  across threads instead of serializing.

---

## pymcap-cli 0.17.0, mcap-codec-support 0.7.0, robo-ws-bridge 0.5.0

Headline: the `bridge` command grows from record/cat into a full live-bridge
toolkit — `info`, `tf`, `diag`, `call`, `pub`, `params`, and `fetch` — backed by
new client APIs in `robo-ws-bridge`; `roscompress` cleans point clouds before
encoding and can drop topics; and `cat` gains `--flat` / `--changed` rendering.

### pymcap-cli 0.17.0

- `bridge` gains seven subcommands against a live Foxglove WebSocket server:
  - `bridge info` (replaces `bridge inspect`) — summarize channels, schemas, and
    advertised services/parameters.
  - `bridge tf` — render the live transform tree.
  - `bridge diag` — render `diagnostic_msgs` status, reusing the same logic as the
    offline `diag` / `tftree` commands (now extracted into `core/diagnostics.py`,
    `core/tf_tree.py`, and shared `display/` renderers).
  - `bridge call` — call a service with `field:=value` request syntax and print
    the decoded response as a table.
  - `bridge pub` — publish to a topic, borrowing its advertised schema.
  - `bridge params` — list, get, and set parameters.
  - `bridge fetch` — download an asset (URDF/mesh) to a file or stdout.
  - The bridge target can now come from `$PYMCAP_BRIDGE` when not passed.
- `roscompress` cleans point clouds before compression: it drops invalid
  `(0,0,0)` / NaN points and stable-sorts the rest by laser ring, shrinking
  fixed-width lidar clouds ~30% at no time cost. Controlled by
  `--clean-pointcloud` (default on).
- `roscompress --exclude-topic-glob` / `-x` skips matching topics (e.g.
  `/debug/*`) before decode, so excluded data is never touched.
- `roscompress` now encodes point clouds on a thread pool, keeping it within
  ~1.7x of a plain `compress` despite the extra codec work.
- `cat` gains shared rendering options (also available on `bridge cat`):
  `--flat` prints one `dotted.path: value` line per leaf, and `--changed`
  highlights values that changed since the previous message. Adds
  `builtin_interfaces` Time/Duration and `geometry_msgs/Quaternion` annotations.

### mcap-codec-support 0.7.0

- New `pointcloud.preprocess.drop_invalid_and_reorder` helper that drops invalid
  `(0,0,0)` / NaN points and stable-sorts remaining points by laser ring,
  reusing `pointcloud2.read_points` / `create_cloud`. Powers `roscompress`
  point-cloud cleaning.

### robo-ws-bridge 0.5.0

- Client-side APIs for the full Foxglove WebSocket surface: `call_service`,
  `advertise` / `publish` / `unadvertise`, `get_parameters` / `set_parameters`,
  and `fetch_asset`. Wires up the `SERVICE_CALL_RESPONSE`, `serviceCallFailure`,
  `parameterValues`, and `FETCH_ASSET_RESPONSE` messages that were previously
  dropped.

---

## pymcap-cli 0.16.0, small-mcap 0.10.0, ros-parser 0.6.0, mcap-codec-support 0.6.1

Headline: `plot` gains array paths, browserless image/SVG export, and clear
feedback about which paths actually matched; message paths now map field access
over sliced/filtered arrays; filtered reads of unchunked files are up to ~10x
faster; and video encoding works again on ffmpeg 7+.

### pymcap-cli 0.16.0

- `plot` expands array-valued message paths into one trace per element index, so
  `"/sensor/joints.position[:].@degrees"` plots every joint. Capped at 64
  columns (with a warning) to guard against huge unsliced arrays.
- `plot -o` renders a static image when the output suffix is `.png`, `.svg`,
  `.pdf`, `.jpg`, or `.webp` — no browser needed, handy over SSH. `.html` and
  interactive display are unchanged. Adds `kaleido` to the `[plot]` extra.
- `plot` embeds the source filename in the figure title for back-reference.
- Before scanning, exporters read the file's summary once and warn when the run
  will be slow or empty: no usable summary (must scan the whole file), a file
  with 0 messages, or a requested topic that is missing or sparse.
- `plot` reports how many samples each message path matched and, on the first
  message of a topic, warns when a path resolves nothing — so a mistyped path
  surfaces seconds in instead of after scanning the whole file. A bad path no
  longer aborts the run; the valid paths still plot.

### small-mcap 0.10.0

- Filtered reads of seekable, unchunked, non-CRC files now seek past the bodies
  of messages excluded by topic or time instead of reading them. On a 524 MB
  unchunked file filtered to a low-volume topic this is ~10x faster in memory
  (11.6 ms → 1.1 ms), and larger from a cold disk cache since the excluded bytes
  are never fetched. Chunked files lacking a usable summary (e.g. broken or
  truncated recordings) still decode correctly.

### ros-parser 0.6.0

- Fix: message-path field access after a slice or filter (e.g. `arr[:].x`,
  `status{level==2}.message`) now maps element-wise over the array and returns a
  list of values, instead of raising "field not found on object of type
  'list'". A raw array field with no slice/index remains invalid.

### mcap-codec-support 0.6.1

- Fix: video encoding used the `-vsync` ffmpeg flag, which was removed in
  ffmpeg 7. Encoding failed with "Unrecognized option 'vsync'" on modern
  builds; it now uses the documented replacement `-fps_mode passthrough`.

---

## pymcap-cli 0.15.0

Headline: fixes a data-loss bug where `compress` / `roscompress` could destroy a
file when the output path resolved to the input.

### pymcap-cli 0.15.0

- Fix: `compress`, `roscompress`, `merge`, and `split` no longer destroy a file
  when an output resolves to one of the inputs. The output is opened for writing
  (which truncates it) before the input is read, so `compress in.mcap -o in.mcap`
  — or any input/output that resolve to the same path, including a relative input
  against an absolute output, a `merge` output equal to an input, or a `split`
  template that produces the input path — wiped the source and left an empty
  result. These cases are now refused up front; use `compress --in-place` to
  rewrite a single file safely.
- Fix: `compress --delete-source` / `--in-place` (and `merge`/`split`
  `--delete-source`) no longer delete or replace sources when the run reported
  read errors, when an output is empty while the source had messages, or — for
  `compress` — when the output has fewer messages than the source. An empty set
  of outputs is no longer treated as success. Intentional drops from dedup or
  time/channel filters are still allowed.
- Fix: `compress` and `roscompress` now remove the partially-written output on
  failure instead of leaving a truncated/zero-byte file behind (previously only
  `compress --in-place` did).

---

## pymcap-cli 0.14.0, small-mcap 0.9.0

Headline: `pymcap-cli compress` is several times faster than the upstream
`mcap compress` on large files, gains in-place and fast-mode options, and the
`index` command adds a web UI plus in-place schema migration.

### pymcap-cli 0.14.0

- `compress` is substantially faster — roughly 5x quicker than `mcap compress`
  on multi-GB files (and more with `--fast`). Chunk reads are offloaded to the
  worker pool, record dispatch avoids per-record overhead, and a chunk's
  message indexes are written in a single pass, so the recompress path is no
  longer serialized on the main thread. Output is byte-identical to before.
- `compress --in-place` rewrites a file in place: it compresses to a temporary
  file alongside the source, validates the output (header + summary), then
  atomically replaces the source. The source is left untouched on any failure.
  Mutually exclusive with `--output` / `--delete-source`; local files only.
- `compress --fast` and `compress --compression-level N` trade a little ratio
  for throughput by selecting a faster zstd level (`--fast` ≈ zstd fast mode:
  roughly 2x compression throughput for ~5% larger output). The default level
  is unchanged. The level now also applies when recompressing inputs that are
  already zstd.
- New `index serve` command hosts a local Datasette-backed web UI over the
  sidecar index database for browsing indexed recordings. Falls back to a
  hardlink or copy when the filesystem does not support symlinks.
- New `index migrate` command upgrades an existing index database to the
  current schema in place.
- `info` renders QoS as compact policy codes, keeping the per-channel table
  narrow.
- Message-path expressions gain new modifiers `.@to_sec`, `.@to_nsec`, and
  `.@clamp(lo, hi)`; element-wise math now also operates on decoded array types
  (memoryview, bytes, bytearray, array.array), not just lists/tuples. Field
  resolution errors suggest close matches, and modifier inputs are type-checked
  up front. Nested filter evaluation is faster.

### small-mcap 0.9.0

- Much faster `MessageIndex` encoding and decoding via vectorized,
  array-based (de)serialization, plus lazy decoding that skips parsing
  entirely when the raw bytes are re-emitted unchanged (e.g. recompression).
  This is the main driver behind the faster `pymcap-cli compress`.
- The writer accepts a configurable zstd compression level, used by
  `pymcap-cli compress --fast` / `--compression-level`.
- Fix: decoding a `MessageIndex` read from a file now clears its cached raw
  bytes, so an index that is decoded and then mutated re-emits the updated
  entries instead of the stale originals.

Also released in the same workspace bump: digitalis 0.10.0,
mcap-codec-support 0.6.0, mcap-ros2-support-fast 0.5.0, pointcloud2 0.5.0,
pureini 0.5.0, ros-parser 0.5.0.

---

## pymcap-cli 0.13.0

### pymcap-cli

- New `msg` command group (`pymcap-cli msg def`, `msg list`, `msg serve`):
  - `msg def` resolves a ROS2 message type to its complete `.msg` definition,
    including dependencies. Interactive terminals get colored schema rendering;
    redirected stdout remains raw `.msg` text for piping.
  - `msg list` prints all `.msg` types defined by a package
    (e.g. `pymcap-cli msg list sensor_msgs`). The release-branch zip used to
    resolve the listing also warms the per-message cache, so subsequent
    `msg def` calls for the same package are offline.
  - `msg serve` hosts a small local web UI for the rosdistro: a package
    index, per-package message lists with repo/source/release info cards,
    and syntax-highlighted definitions with hyperlinked cross-references
    plus a Copy button. Light/dark themes via `prefers-color-scheme`, fluid
    responsive layout, same release-zip cache as `msg list`.
- `index scan` is significantly faster on large directory trees and slow
  remote mounts by reusing directory-entry stat data, walking directories in
  parallel, and streaming live progress while scanning.
- `index tree` adds a directory-oriented view of indexed recordings, and
  `index query` adds folder filtering plus richer sort keys for path, start,
  end, size, messages, duration, discovery time, observation time, and file
  modification time.
- `index topics` and `index schemas` now expose richer per-channel statistics
  and sorting, using shared channel-stat rendering with the main `info`
  output.
- New `index sessions`, `index errors`, and `index timeline` subcommands help
  inspect recording groups, failed scans, and capture activity over time.
- The index database schema was migrated to compact interned channel/schema
  tables with compressed channel metadata, stored compression aggregates, and
  consolidated v7 schema records. Existing indexes are migrated forward by the
  normal index database machinery.
- `index --force-rebuild` refreshes derived rows for already-indexed content,
  and index queries avoid more unnecessary joins for faster result rendering.
- Index duration math now ignores clearly invalid pre-2000 message timestamps,
  falls back to chunk time ranges when message start times are bogus, and caps
  displayed durations at 30 days to avoid clock-desync outliers.

---

## pymcap-cli 0.12.0, mcap-codec-support 0.5.0

Headline: `pymcap-cli` adds `tf-get`, payload-aware comparison for `diff`
and `duplicates`, and a consolidated `process` pipeline for streaming MCAP
transforms.

### pymcap-cli 0.12.0

- New `tf-get` command looks up the transform between two TF frames from
  `/tf_static` and `/tf` in an MCAP file. It prints the composed
  translation/rotation and the traversal path used to resolve the lookup.
- `tf-get --at` resolves dynamic TF lookups at a requested RFC3339 or
  nanosecond timestamp. Dynamic edges are interpolated between bracketing
  samples, while static edges remain time-invariant; out-of-range requests
  fail with an extrapolation error.
- `diff --compare-payloads` verifies raw message payloads after the fast
  index comparison matches, and reports the first payload/header mismatch
  instead of treating matching timestamps as sufficient.
- `duplicates --compare-payloads` can require byte-level payload equality
  before grouping files as duplicates. Payload verification uses an
  aggregate digest fast path before falling back to the first mismatching
  message.
- `duplicates` now rebuilds missing summaries and complete message indexes
  in memory by default, so recordings without usable summary data are
  checked instead of skipped. Use `--no-rebuild-missing` to keep the old
  skip behavior.
- `process` now covers the streaming MCAP transform pipeline in one pass:
  recovery, topic/time filtering, metadata/attachment filtering,
  deduplication, latching, topic rename/alias, channel merging, time
  offsets, decimation, rechunking, and multi-output splitting.
- `process` adds split modes for duration, explicit timestamps, message-path
  expression changes, and maximum accumulated message bytes. Split outputs
  use `--output-template`; single-output processing continues to use
  `--output`.
- `process --rechunk-strategy=pattern` and `rechunk --strategy pattern` can
  group channels by schema name with `--rechunk-schema-pattern` /
  `--schema-pattern`, evaluated after topic patterns.
- `process` and `rechunk` add rechunk resource controls:
  `--rechunk-max-groups` / `--max-groups` caps concurrent chunk groups per
  output segment, and `--rechunk-max-memory` / `--max-memory` caps total
  uncompressed bytes buffered across in-flight rechunk groups.
- `rechunk` now defaults to `--strategy all`, putting each topic in its own
  chunk group unless `none` or `pattern` is requested. The previous
  size-analysis `auto` strategy was removed.

---

## pymcap-cli 0.10.0, small-mcap 0.8.0, mcap-codec-support 0.3.0, pureini 0.4.0, robo-ws-bridge 0.4.0

Headline: `pymcap-cli` adds MCAP doctor checks, live Foxglove bridge
inspection/recording/cat, `tf-export`, better split/filter/merge
processing, and Pillow-based image export. Supporting packages add Python
3.14 stdlib zstd support, safer MCAP ID remapping, bridge service/graph
state, and a slimmer codec-support surface.

### pymcap-cli 0.10.0

- New `doctor` command validates MCAP container structure and indexes.
  Findings are grouped by code by default, `--show-all` prints every
  finding, and `--strict-message-order` can promote non-monotonic message
  timestamps to errors.
- New `bridge` command group for live Foxglove WebSocket bridges,
  available through the `bridge` extra. The default command inspects
  server metadata, channels, services, status messages, and connection
  graph data, with table or JSON output, optional compressed JSON,
  sorting, and `--watch`.
- New `bridge record` captures live bridge topics into an MCAP file.
  Topic selection mirrors `ros2 bag record`: exact topic lists, `--all`,
  regex includes, exact / regex excludes, `--duration`,
  `--message-limit`, compression/chunk options, and live progress.
- New `bridge cat` streams decoded live bridge messages to Rich TTY
  panels or JSONL. It shares the `cat` renderer and supports topic
  filters, MessagePath `--query`, `--grep`, case-insensitive grep,
  limits, duration, and byte-rendering modes.
- New `get attachment` and `get metadata` commands extract
  summary-indexed attachment bytes and metadata JSON by name. Attachments
  can be disambiguated with `--offset`; metadata records with the same
  name are merged with later values winning.
- New `tf-export` command reconstructs `urdf`, `sdf`, or `json` robot
  descriptions from `/tf_static` (and optionally `/tf` at a snapshot
  timestamp). Validates tree shape (rejects cycles, multi-parent frames
  without `--allow-multi-parent`, and multi-root trees without
  `--root`).
- `split` adds `--max-size` (e.g. `1G`, `500MB`, `2GiB`) to start a new
  segment when accumulated input payload exceeds the budget. Segment
  count is dynamic; segments may overshoot by up to one input chunk's
  worth, and output file size depends on output compression.
- `split --expression` adds `--hysteresis`, `--hysteresis-count`,
  `--keep-trailing-context`, and `--keep-trailing-count` to avoid noisy
  value-change splits and duplicate target-topic context into the
  previous segment after a transition.
- `merge` adds `--dedup-identical` to drop messages whose
  ``(channel_id, log_time, payload-hash)`` was already written.
  Useful when overlapping inputs would otherwise write the same
  message twice. Hashing uses the optional ``xxhash`` package when
  installed (~2x faster wall time on multi-MB payloads) and falls
  back to CPython's builtin ``hash(bytes)`` otherwise. Skips forced
  chunk decoding for chunks whose time range doesn't overlap any
  other input's chunk range, so non-overlapping merges keep the
  fast-copy path.
- `cat` adds `--grep` / `--grep-ignore-case` for decoded scalar-value
  searches. Byte arrays are skipped during grep so image and point-cloud
  payloads do not dominate the search cost.
- `cat` TTY output now renders decoded messages as a tree that annotates
  ROS constants and Foxglove enum wrapper fields with enum names while
  leaving JSON output stable.
- `filter` adds shell-style topic globs (`--topic-glob`,
  `--exclude-topic-glob`), topic inversion (`--invert-topics`),
  time-window inversion (`--invert-time`), and relative start/end anchors
  such as `@5s`, `start+5s`, and `end-30s`.
- `filter` and `split` add `--latch` and `--latch-from-metadata` so
  transient-local topics such as `/tf_static` are preserved through
  trimming and replayed into split outputs.
- `export-images` now uses Pillow instead of `imagecodecs` for raw image
  messages and requested re-encoding. Native compressed-image export
  still writes source bytes directly and preserves known source
  extensions; `pymcap-cli[image]` now installs Pillow only.
- `bag2mcap` and `convert` now exit successfully without creating an
  output file when the ROS 1 bag or ROS 2 DB3 input contains no
  connections/topics.
- Invalid `--compression` values are rejected at CLI parse time across
  transform commands before any input paths are opened.
- Progress bars no longer overshoot when a command rereads stream data
  after scanning summaries or indexes.
- Transform commands now share the staged processor pipeline for
  filtering, splitting, latching, deduplication, and ID-sensitive chunk
  copy decisions. Chunks are fast-copied only when the active processors
  say their message scope is safe.
- Merging inputs that require schema or channel ID remapping now decodes
  every chunk from the affected input stream, preventing stale in-chunk
  Schema/Channel records from leaking into the output.
- Optional commands now report targeted install hints for missing extras;
  `pymcap-cli[all]` includes the new `bridge` extra.

### small-mcap 0.8.0

- zstd compression/decompression can use Python 3.14's
  `compression.zstd` module, with the existing third-party `zstandard`
  backend retained for older interpreters. Missing-backend errors now
  name both accepted zstd providers.
- `Remapper` tracks streams where schema or channel IDs were reassigned,
  including deduplication to a different ID, so processors can avoid
  unsafe raw chunk copies after remapping.
- `Remapper` can reserve output-only schema and channel IDs without
  colliding with incoming streams, and keeps the schema -> channel ->
  message remap flow explicit for callers that inspect remap state.

### mcap-codec-support 0.3.0

- The point-cloud package exposes `is_compressed_codec_available()` so
  callers can detect whether a compressed point-cloud backend is
  importable before selecting that path.
- Raw-image JPEG encoding uses Pillow instead of `imagecodecs`; the
  `video` extra now brings in Pillow alongside PyAV and NumPy.
- MP4 file-writing helpers moved to `pymcap-cli`; `mcap-codec-support`
  no longer owns file export concerns.

### pureini 0.4.0

- Point-cloud zstd encode/decode paths support Python 3.14's stdlib
  `compression.zstd` module and keep the existing `zstandard` fallback
  for older Python versions.

### robo-ws-bridge 0.4.0

- `WebSocketBridgeClient` now tracks advertised services, remove-status
  events, and connection-graph updates. It exposes `services` and
  `connection_graph`, supports connection-graph subscribe/unsubscribe
  callbacks, and restores the graph subscription after reconnects.

---

## pymcap-cli 0.9.0, small-mcap 0.7.0

Headline: a new `duplicates` command for finding redundant MCAP files
across a directory, and `--delete-source` on every transform command for
in-place pipelines. Plus a logging cleanup so commands are quiet by default
and chatty under `-v`.

### pymcap-cli 0.9.0

- New `duplicates` command — content-based detection of duplicate MCAPs
  across a directory of files. Works off message-index metadata (no full
  decode) and shares the comparison engine with `diff`, so the two stay
  consistent.
- New `--delete-source` flag on `compress`, `filter`, `merge`, `process`,
  `rechunk`, `recover`, and `split`. The input MCAP is removed only after
  the output is written successfully — handy for in-place pipelines
  without a wrapper script.
- Global `--verbose / -v` and `--quiet`. All commands now route
  diagnostics through `logging`; results stay on stdout, so piping is
  unchanged.
- Filtered exports (`--topic`, schema-aware exporters) report accurate
  progress totals instead of overshooting — `get_total_message_count`
  now respects the include predicate.

### small-mcap 0.7.0

- `read_info_approximate` is much faster on indexed files: each chunk's
  entire `MessageIndex` group is read in one `stream.read()` and parsed
  from a `BytesIO` slice instead of seek+read per record. On a 52 GB /
  17 045-chunk file the cold-cache cost drops from ~2.3 s to ~250 ms
  (≈9×). `pymcap-cli`'s `info` / `du` summaries inherit the speedup.

---

## pymcap-cli 0.8.0, small-mcap 0.6.0, mcap-codec-support 0.2.0 (new), mcap-ros2-support-fast 0.4.0, digitalis 0.9.0, pointcloud2 0.4.0, robo-ws-bridge 0.3.0, websocket-proxy 0.6.0

Headline: `pymcap-cli` learns a real exporter framework with a stack of
new output formats; bulk MCAP processing matches or beats Go's `mcap` CLI
on every workload tested; codec helpers move into a new
`mcap-codec-support` package so non-CLI consumers can reuse them.

### pymcap-cli 0.8.0

New exporters and commands:

- `export-parquet` — one Parquet file per topic plus a
  `_topics.parquet` index. Arrow types follow the ROS 2 schema (uint8
  stays uint8, float32 stays float32 — no silent BIGINT/DOUBLE
  promotion). PointCloud2 payloads come out as `LIST<STRUCT<x,y,z,…>>`
  with original dtypes preserved; `CompressedPointCloud2` is
  decompressed transparently. `_log_time`, `_publish_time` and any
  `builtin_interfaces/Time` field land as `TIMESTAMP_NS` so SQL date
  arithmetic works without manual ns math. Image, video and audio blobs
  are skipped by default; pass `--include-blobs` to keep them. On a
  6.3 GB MCAP, end-to-end throughput is roughly 700 MB/s cold cache.
- `export-csv`, `export-json` — flat per-topic dumps.
- `export-geo` — geojson, kml, or gpx from NavSatFix-style topics.
- `export-images` — extract image messages (compressed or raw) to disk.
- `export-pcd` — point-cloud topics to per-message PCD files.

`plot`, `video`, `roscompress` and `rosdecompress` are now driven by the
same framework, so threading and chunk handling are consistent across
all of them.

Other features:

- `split --expression / -E <message-path>` opens a new segment every
  time the evaluated value of a `ros-parser` message path changes on
  the target topic. Other topics stick with the current segment. Chunks
  with no target-topic messages fast-copy without decoding.
- `split` gains explicit overwrite policies.
- `roscompress` adds a JPEG path for compressing image topics.

Performance:

- `cat` defaults to `--bytes smart`: payloads ≤64 bytes still print as
  int lists, anything larger collapses to `<N bytes>`. On a 1.1 GB file
  with PointCloud2 messages, `cat` drops from ~31 s to ~0.47 s
  (~65× faster). `ints`, `base64` and `skip` modes are still available.
- Filter / compress / decompress / merge match or beat the Go `mcap` CLI
  on every bulk workload tested — up to ~7× on fast-copy zstd→zstd and
  ~3× on compress. Chunks are stream-copied without per-chunk
  allocation, and decompression of upcoming chunks runs on a worker
  pool while the main thread writes the current one. A new `RECOMPRESS`
  path handles compression-only mismatches by decompressing and
  recompressing the chunk payload without decoding messages.
- `du` and `info` use `read_info_approximate` for much faster summary
  reads on large files where exact message counts aren't needed.

### small-mcap 0.6.0

- New `read_info_approximate(...)` for fast summaries when you don't
  need exact message counts. Used by `pymcap-cli du` and friends.
- Stream-copy chunk path: `_CRCWriter.copy_from` and
  `McapWriterRaw.add_chunk_raw` pipe raw chunk bytes input → output
  through a reusable buffer with one CRC pass — backs the Go-mcap-class
  bulk speeds in `pymcap-cli`.
- `stream_reader` honors `lazy_chunks=True` (previously a no-op), so
  bulk metadata scans skip over chunk bodies.

### mcap-codec-support 0.2.0 (new package)

Extracted from `pymcap-cli`. Contains the video and point-cloud encoder
/ decoder factories, schemas, and compression backends. Lets non-CLI
consumers like `websocket-proxy` reuse them without pulling in CLI
dependencies. Existing `pymcap-cli[video]` / `[pointcloud]` extras
transparently resolve through the new package; the old point-cloud
transformer module path keeps a compat shim.

### mcap-ros2-support-fast 0.4.0

- Encoder accepts numpy `ndarray`s directly for primitive arrays;
  encode paths for `uint8` / `int32` / `float64` arrays are tightened.
- Wrong-sized fixed arrays raise `ValueError` immediately instead of
  silently truncating or producing a `struct.error` deep in
  `struct.pack`.

### digitalis 0.9.0, pointcloud2 0.4.0, robo-ws-bridge 0.3.0, websocket-proxy 0.6.0

Internal-only release alongside the wave. `websocket-proxy` picks up
the codec-support extraction; the others are tag bumps with no
user-visible API changes.

---

## pymcap-cli 0.7.0, small-mcap 0.5.0, websocket-proxy 0.5.0, mcap-ros2-support-fast 0.3.0

### pymcap-cli 0.7.0

- New `diff` command — compares two MCAP files using their message
  indexes. Fast and metadata-driven, no full decode required.
- RIHS01 schema hashing is implemented end-to-end, so schema identity
  matches the ROS 2 standard.
- `info` summaries print precise start and end times instead of rounded
  output.

The other three packages in this wave are internal-only bumps.

---

## pymcap-cli 0.6.0

- The `processor` pipeline preserves the source MCAP's profile in its
  output. Previously the profile could be reset on rewrite, which
  confused downstream tools that key off it.

---

## pymcap-cli 0.5.0, small-mcap 0.4.0, ros-parser 0.4.0, pureini 0.3.0, websocket-proxy 0.4.0

Headline: ROS 1 `.bag` files become first-class inputs via the new
`bag2mcap` command, and `roscompress` video encoding collapses to a
single ffmpeg process.

### pymcap-cli 0.5.0

- New `bag2mcap` command — pure-Python ROS 1 bag v2.0 reader and
  converter to MCAP with the `ros1` profile. Supports `none`, `bz2`,
  and `lz4` compressed bags.
- `roscompress` ImagePipeEncoder: encodes JPEG/PNG straight to
  H.264/H.265 in a single ffmpeg `image2pipe` process, replacing the
  previous per-frame `ffprobe` + `ffmpeg` decode subprocesses. Frame
  counts are now exact: pending message metadata is buffered and paired
  with encoder output rather than estimated.
- Docs additions for `diag`, `plot`, `rosdecompress`, plus updated `cat`
  examples.

The other four packages in this wave carry the supporting pieces for
the above (decoder factories used by `rosdecompress`, etc.); no
independently user-visible features.

---

## pymcap-cli 0.4.0, digitalis 0.8.0, mcap-ros2-support-fast 0.2.0, pureini 0.2.0, robo-ws-bridge 0.2.0, ros-parser 0.3.0, websocket-proxy 0.3.0

Headline: a slate of new inspection commands — `diag` for ROS 2
diagnostics, `plot` for time-series, `rosdecompress` to undo
`roscompress` — and dynamic ROS 2 message resolution via `rosdistro`.

### pymcap-cli 0.4.0

- New `diag` command — reads `diagnostic_msgs/DiagnosticArray` and gives
  a scannable view of system health. Defaults to showing only WARN /
  ERROR / STALE components. Modes: summary table (with Hz and a colored
  sparkline timeline per component), `--tree`, `--inspect[-all]`, and
  `--json` (with `frequency_hz` and `level_durations_s`). Filterable by
  level, name, and hardware ID. Defaults scan both `/diagnostics` and
  `/diagnostics_agg`.
- New `plot` command — extracts time-series via `ros-parser` message
  paths and renders interactive Plotly charts. Multiple overlaid
  series, text-to-number mapping for string fields, named labels
  (`Label=/topic.field`), LTTB downsampling (`-d N`), byte-level
  progress bar, `--xy` mode for trajectory plots, Scattergl for WebGL
  acceleration. Plotly is an optional dependency (`plot` extra).
- New `rosdecompress` command — reverses `roscompress`: converts
  `CompressedVideo` back to `CompressedImage` / `Image` and
  `CompressedPointCloud2` back to `PointCloud2`. Supports both PyAV and
  ffmpeg-CLI backends.
- `cat` gains `-o/--output` (with progress bar), `--bytes
ints/base64/skip` for binary-field serialization, auto-truncation of
  bytes in TTY display, and a message-count summary on file write.
- New `all` extra combining `video`, `pointcloud`, and `plot`.

### ros-parser 0.3.0

- Dynamic message-package resolution via `rosdistro`: replaces the
  previous hardcoded list of GitHub repos with on-demand lookup of
  `distribution.yaml`, so any ROS 2 package can resolve.
- Fix: `MathModifier` validation for `@rpy` and `@quat` now returns
  synthetic `MessageDefinition`s so subsequent field access (`.yaw`,
  `.roll`, …) validates correctly.

The other five packages in this wave are internal-only bumps.

---

## pymcap-cli 0.3.0, digitalis 0.7.0, ros-parser 0.2.0, small-mcap 0.3.0

### digitalis 0.7.0

- New live Plot panel for the inspector — Braille-character line chart
  for live numeric fields, with a numpy-backed circular `TimeSeriesBuffer`,
  multi-series, zoom, and auto-fit.
- ScanLevelIndicator and channels-table updates for cleaner scan-depth
  feedback and richer aggregation.

### small-mcap 0.3.0

- Non-seekable stream handling and parallel decompression in benchmark
  paths.

### pymcap-cli 0.3.0, ros-parser 0.2.0

- Tag bumps to align with the inspector and small-mcap changes; no
  user-visible surface changes.
- Interactive VHS scripts and GIFs added for several `pymcap-cli`
  commands, used in the docs.

---

## pymcap-cli 0.2.0, small-mcap 0.2.0, websocket-proxy 0.2.0

### small-mcap 0.2.0

- `pread`-based chunk processing in the reader. The chunk reader does
  one `pread(...)` per chunk rather than `seek` + `read`, removing a
  class of races and making parallel decompression safe.

### pymcap-cli 0.2.0

- Persistent thread-local codec contexts for image decoding — replaces
  per-frame `av.open(BytesIO(...))` with reusable contexts for JPEG and
  PNG, with a container-based fallback for unrecognised formats. Most
  of the per-frame overhead in image-heavy decode paths goes away.

### websocket-proxy 0.2.0

- `pymcap-cli` is now an explicit dependency. `VideoEncoder`,
  `EncoderConfig`, `detect_encoder`, `calculate_downscale_dimensions`,
  `build_encoder_options`, `PointCloudCompressor`, and the schema
  constants all live in `pymcap_cli.image_utils` and are imported from
  there instead of duplicated. The voxel-based point-cloud transformer
  is replaced by a `pureini`-based one.

### MCAP Web Inspector

(packaged with the wave; not separately versioned)

- JSON schema is the single source of truth for types: TS types are
  generated via `json-schema-to-typescript`, all component fields move
  from camelCase to snake_case, `bigint` is dropped from
  `McapInfoOutput` (converted at the boundary in `stats.ts`), and a
  `--link` flag is added.
- Metadata and attachment support: `McapInfoOutput` gains optional
  `metadata` and `attachments`; new `MetadataInfo` and `AttachmentInfo`
  shapes; `ChannelInfo` and `SchemaInfo` carry additional properties.
- `/view` page UX: drop the in-page `FileDropzone`, switch `FileInfo`
  to a responsive `SimpleGrid` (2/3/4 cols), wrap `CompressionTable` in
  a collapsed `Accordion`, and reduce `ScanStepper` to two steps with a
  subtle "Run exact scan…" link.
