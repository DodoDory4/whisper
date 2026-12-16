// Whisper.app launcher: runs whisper.py as a child process so macOS attributes
// microphone / keyboard permissions to "Whisper" (this app) instead of Python.
#include <signal.h>
#include <spawn.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
static pid_t child = 0;

static void forward(int sig) {
    if (child > 0) kill(child, sig);
}

int main(void) {
    char *argv[] = {WHISPER_PYTHON, "-u", WHISPER_SCRIPT, NULL};
    if (chdir(WHISPER_DIR) != 0) return 78;
    setenv("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", 1);
    signal(SIGTERM, forward);
    signal(SIGINT, forward);
    signal(SIGHUP, forward);
    if (posix_spawn(&child, WHISPER_PYTHON, NULL, NULL, argv, environ) != 0) return 1;
    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
