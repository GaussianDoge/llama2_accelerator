# Launch the standalone application with the Vitis XSDB debugger.
set root [file dirname [file dirname [file normalize [info script]]]]
set output [file join $root output]
set demo [file join $output jtag_demo]
set xsa [file join $output accelerator_wrapper.xsa]
set bitstream [file join $demo accelerator_wrapper.bit]
set ps_init [file join $demo ps7_init.tcl]
set elf [file join $demo stories_demo.elf]

foreach path [list $xsa $bitstream $ps_init $elf] {
    if {![file readable $path]} {
        error "Missing demo file: $path"
    }
}

connect
targets -set -filter {name =~ "*Cortex-A9* #0"}
rst
fpga $bitstream
loadhw $xsa
source $ps_init
ps7_init
ps7_post_config
dow $elf
con
puts "Stories260K is running. Open the board UART at 115200 baud, 8N1."
