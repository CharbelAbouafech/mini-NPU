# simulate.tcl - runs the testbenches in the mini_npu project
#
# In the Vivado Tcl console, from the repo folder, after create.tcl:
#   source scripts/simulate.tcl                          runs tb_mini_npu_top
#   set argv tb_npu_ppu; source scripts/simulate.tcl     runs one testbench
#   set argv all; source scripts/simulate.tcl            runs all of them
#
# Each testbench writes PASS or FAIL to results_<tb>.txt. The results are copied to sim/ and printed at the end.

set current_dir [file normalize [file dirname [info script]]]
set repo_dir [file dirname $current_dir]
set proj_dir [file join $repo_dir proj]

set xpr_file [file join $proj_dir mini_npu.xpr]
if {![file exists $xpr_file]} {
    error "No Vivado project found in $proj_dir. Run create.tcl first."
}
if {[llength [get_projects -quiet]] == 0} {
    open_project $xpr_file
}

if {![info exists argv] || [llength $argv] == 0} {
    set tbs tb_mini_npu_top
} elseif {$argv eq "all"} {
    set tbs {}
    foreach f [lsort [glob [file join $repo_dir sim tb_*.v]]] { lappend tbs [file rootname [file tail $f]] }
} else {
    set tbs $argv
}

set sim_run_dir [file join $proj_dir mini_npu.sim sim_1 behav xsim]
set_property -name {xsim.simulate.runtime} -value {all} -objects [get_filesets sim_1]

set results {}
foreach tb $tbs {
    set_property top $tb [get_filesets sim_1]
    if {[catch {launch_simulation -simset sim_1 -mode behavioral} err]} { puts "ERROR: $tb: $err" }
    catch {close_sim -force}

    set results_path [file join $sim_run_dir results_$tb.txt]
    if {[file exists $results_path]} {
        file copy -force $results_path [file join $repo_dir sim results_$tb.txt]
        set fh [open $results_path r]; set line [string trim [gets $fh]]; close $fh
    } else {
        set line "no results file"
    }
    lappend results [format "%-24s %s" $tb $line]
}

puts ""
foreach r $results { puts $r }
