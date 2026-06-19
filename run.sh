# landmark_extract
python preprocessing/face-alignment/landmark_extract.py --video_root /mnt/e/data/idforgev1/ --file_list /mnt/e/data/idforgev1/video_list_test.txt --out_dir output/landmark/

# align_mouth

python preprocessing/align_mouth.py --video_root /mnt/e/data/idforgev1 --file_list /mnt/e/data/idforgev1/video_list_test.txt --landmark_dir output/landmark/ --out_dir output/mouth/

# evaluate

#    python evaluation/evaluate.py --video_root $video_root --file_list $file_list --mouth_dir $cropped_mouth_dir