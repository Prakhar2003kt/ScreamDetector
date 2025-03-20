{pkgs}: {
  deps = [
    pkgs.unzip
    pkgs.glibcLocales
    pkgs.ffmpeg-full
    pkgs.postgresql
    pkgs.openssl
  ];
}
