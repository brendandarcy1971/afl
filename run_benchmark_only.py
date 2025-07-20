#!/usr/bin/env python3
"""Run only the benchmark report to test training convergence."""

import sys
import os
from pathlib import Path

# Change to project root
os.chdir(Path(__file__).parent)
sys.path.append(str(Path(__file__).parent))

try:
    from pipelines.reporting_pipeline import ReportingPipeline
    
    print("🔄 Generating benchmark report with training convergence...")
    
    pipeline = ReportingPipeline()
    results = pipeline.run(['benchmark'])
    
    if results['status'] == 'success':
        benchmark_path = results['reports']['benchmark']
        print(f"✅ Benchmark report generated: {benchmark_path}")
        
        # Check if training convergence section is there
        with open(benchmark_path, 'r') as f:
            content = f.read()
            
        if "📈 TRAINING CONVERGENCE" in content:
            print("✅ Training convergence section found!")
            
            # Extract and show the section
            lines = content.split('\n')
            start_idx = None
            end_idx = None
            
            for i, line in enumerate(lines):
                if "📈 TRAINING CONVERGENCE" in line:
                    start_idx = i
                elif start_idx is not None and line.startswith("📋 SUMMARY"):
                    end_idx = i
                    break
            
            if start_idx is not None:
                end_idx = end_idx or len(lines)
                convergence_section = '\n'.join(lines[start_idx:end_idx])
                
                if len(convergence_section.strip()) > 50:  # More than just the header
                    print("\n📊 Training Convergence Section Preview:")
                    print("-" * 50)
                    print(convergence_section[:500] + "..." if len(convergence_section) > 500 else convergence_section)
                else:
                    print("⚠️  Training convergence section found but appears empty")
                    
        else:
            print("❌ Training convergence section NOT found")
            
    else:
        print(f"❌ Report generation failed: {results.get('error', 'Unknown error')}")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()