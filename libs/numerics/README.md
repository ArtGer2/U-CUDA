# Numerics module

## Purpose

Provides CPU integration and native compilation of generated KRS code. It is the CPU execution counterpart to the CUDA module and supports CPU fallbacks and comparisons.

## Public API and internals

`integrator.h` exposes CPU integration; `krs_cpu.h` exposes compilation/loading and diagnostics for user-generated schemes.

The module also owns `multistep_bdf.h` (CPU BDF using the common runtime driver),
SPICE parsing and KiCad import. KiCad CLI invocation uses native Windows process
support or the POSIX platform process API; imports never require GUI. Numerical
regression and benchmark workloads cover fixed/adaptive/BDF and DAE paths.

## KiCad transient analysis

The strict `spice_import` entry point produces native DAEs. For Phase,
`spice_import_for_phase` reads a missing `.tran` from the adjacent KiCad
`.wbk` file. An explicit netlist analysis takes precedence.

The optional circuit worker sets `SpiceImportOptions::verify_transient` for
transient candidates that will be checked against an independent ngspice run.
This enables memoryless voltage-controlled switches and static networks in
that path. Phase keeps its event-driven switch handling. Diodes combine AREA
and M for parallel junctions. XSPICE gain accepts single-ended voltage ports
and constant gain and offsets. This path also checks PSpice VSWITCH, simplified
MOS3 (explicit KP and VTO, optional THETA, RD, RS, CGSO and CGDO), body diode
leakage, diode BV/IBV, AM and SFFM sources. Other MOS3 physical corrections
are rejected. UIC loops of linear capacitors redistribute charge to satisfy
the voltage constraints. For hysteresis and digital circuits the Python panel
can also verify a separate CPU event model. An unsuccessful check retains
the ngspice backend when available.

On Windows, Phase can use KiCad's `ngspice.dll` for switch and digital models
and for explicit Gear integration or charge tolerance with coupled inductors.
These snapshots expose node voltages on CPU only. The import summary identifies
the engine. Explicit component simplifications keep the native importer.
When the library is unavailable and native equations exist, check the import
notes for ignored integration settings before relying on the trajectory.

## Dependencies and consumers

Target `ucuda::numerics` depends on equations and privately on platform, dynamic loading, and threads. CUDA, analysis and application (`compute_services`, circuit import) consume it.

It must not depend on CUDA, storage, application, plotting, or UI. Platform remains private because public numerical APIs do not expose OS handles or paths.

## Runtime data flow and ownership

Numerics receives domain systems or generated host source, performs CPU integration or compiles a temporary native library, and returns ordinary results and diagnostics. Temporary files, dynamic-library handles, and compiler processes are owned and cleaned up inside the module.

## Change this when

Edit `integrator.cpp` for CPU stepping and `krs_cpu.cpp` for compiler invocation, temporary libraries, symbol loading, or diagnostics.

## Build and checks

Build with `cmake --build --preset windows-debug --target ucuda_numerics` or the Linux equivalent. Required checks are listed in [AGENTS.md](AGENTS.md).

## Compatibility and platforms

MSVC is the native compiler path on Windows and GCC is used on Linux. Preserve generated ABI, solver defaults, floating-point precision, and step ordering so CPU/GPU comparisons remain meaningful.

See [the library map](../README.md), [the architecture document](../../ARCHITECTURE.md), and [integration notes](../../INTEGRATION.md).
