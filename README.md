# Fondly renderer

Turns a set of photos into a short narrated film: each photo is painted as a storybook scene, a few are animated,
a narrator reads a short script over procedurally generated music, and ffmpeg assembles it.

This repo only holds the render job. It is started by the Fondly site when an order is paid and takes its work from
the site's private queue; no customer data lives here or appears in the logs.

Fonts: Fraunces and Inter, both under the SIL Open Font License 1.1 (https://openfontlicense.org).
