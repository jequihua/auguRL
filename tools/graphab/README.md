# Graphab and Java

Graphab is a program of others that auguRL can call as a second scorer. It
is not part of this repository, and neither is Java. The package works
without them; only the comparison with Graphab and the tests of it need
them.

## What to get

| What | Which |
| --- | --- |
| Graphab | The file `graphab-2.8.8.jar`, version 2.8.8, from Graphab's own project page. SHA-256 `8830e486f5fdd1a9818d0db08976fa9bdb541cb93b4010bb85aaa57df3221456`. The stored results that the tests compare with were made with this file. |
| Java | Any Java 17. The stored results were made with Eclipse Temurin 17.0.21+9 on Windows. |

## Where to put them

Either name them, which works from any folder:

- the variable `AUGURL_GRAPHAB_JAR`, the path of the jar;
- the variable `AUGURL_JAVA`, the path of the Java program, unless `java` is
  on the `PATH`.

Or, for the tests alone, put them beside this page: the jar into this folder,
`tools/graphab/`, and a Java runtime into `tools/jre/<any name>/`, so that
`tools/jre/<any name>/bin/java` exists. The tests look at the two variables
first, then at these folders, then at `java` on the `PATH`. Git ignores both
places.

The package itself reads only what it is given: the options of the command
line, the settings file, and the two variables (see the README).
